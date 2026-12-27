"""Run native-SNR generation with a fixed endpoint. Scoring follows a global seal."""
from pathlib import Path
import sys, time, json, fcntl, traceback, subprocess, os
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from zqbench import runtime as rt
from zqbench.common import load_config, read_json, read_manifest, verify_inputs, sha256, write_json, code_snapshot, verify_models
BASE=ROOT.parent
OUT=BASE/'run'
CFG=load_config(ROOT/'configs/curve.json')
DEV=CFG['devices']
CAP=float(os.environ.get('CURVE_GPU_HOURS','100'))
def update(stage,**info):
    v=dict(utc=rt.utc(),stage=stage,cap_gpu_hours=CAP,**info)
    write_json(BASE/'status.json',v)
    print(json.dumps(v),flush=True)
def check_inputs():
    native=CFG['native_snr']
    assert sha256(CFG['manifest'])==native['manifest_sha256']
    assert sha256(ROOT/'configs/curve_selection.json')==native['panel_selection_sha256']
    assert sha256(ROOT/'data/manifest.json')==native['source_manifest_sha256']
    base=verify_inputs()
    seen={r['pair_id']:r for r in read_manifest(ROOT/'data/manifest.json')}
    rows=read_manifest(CFG['manifest'])
    assert len(rows)==150
    for t in native['levels']:
        selection=[r for r in rows if r['snr_target_db']==t]
        assert [r['source_pair_id'] for r in selection]==read_json(ROOT/'configs/curve_selection.json')['selected']
        assert len({r['speaker_id'] for r in selection})==len(selection)==30
        assert set(Counter(r['target_id'] for r in selection).values())=={3}
        assert sorted(Counter(r['stratum'] for r in selection).values())==[10]*3
        for r in selection:
            assert r==dict(seen[r['source_pair_id']],pair_id=r['pair_id'],id=r['pair_id'],
                           source_pair_id=r['source_pair_id'],snr_target_db=t)
    verify_inputs(CFG['manifest'],include_calibration=False)
    assert verify_models(CFG)['status']=='PASS'
    # The public release carries the earlier calibration with host identifiers removed.
    prior=BASE/'prior_calibration.json'
    if sha256(prior)!='201eb151d1199bc10c21086616c1586fe9ead060bd0ee19b29b63cc0c63a6612':
        raise ValueError('Unexpected public calibration receipt')
    if native['prior_calibration_sha256']!='d131b7572faa579c6509750d83ccbe61571019267a1e61f664c9f46843fcc661':
        raise ValueError('Unexpected original calibration identity')
    rec=read_json(prior)
    ref=read_json(ROOT/'configs/fair_whisper.json')
    assert rec['formal_panel_used'] is False and rec['proxy_gate_passed'] is True and rec['victim_queries']==0
    assert rec['identity']['calibration_manifest_sha256']==base['calibration']['manifest_sha256']
    assert rec['selected_zq']==ref['zq'] and rec['identity']['config_file_sha256']==sha256(ROOT/'configs/fair_whisper.json')
    for method in ['utlsa','zq']:
        for k,v in ref[method].items():
            if k not in ('candidate_selection','max_init_seconds'):
                assert v==CFG[method][k]
    return rec
def wait_cards(devices):
    while True:
        try:
            inv=rt.device_inventory(devices)
            if min(g['free_mib'] for g in inv)>18000: return
        except RuntimeError as ex:
            if 'Selected GPUs already' not in str(ex):raise
        update('waiting_for_idle_cards',devices=devices)
        time.sleep(60)
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    update('checking_inputs')
    old=check_inputs()
    if not (OUT/'workspace_identity.json').exists():
        write_json(OUT/'code_snapshot.json',code_snapshot())
    else:
        rt.check_identity(read_json(OUT/'workspace_identity.json')['identity'],CFG)
    if not (OUT/'memory_profile.json').exists():
        wait_cards(DEV)
        update('profile',devices=DEV)
        rt.profile(CFG,OUT,DEV,CAP)
    profile=read_json(OUT/'memory_profile.json')
    rt.check_identity(profile['identity'],CFG)
    if not (OUT/'calibration.json').exists():
        write_json(OUT/'calibration.json',dict(identity=profile['identity'],recalibrated=False,
          policy='prior_round2_fixed_hyperparameters_no_new_gate',
          portable_receipt_sha256=sha256(BASE/'prior_calibration.json'),origin_sha256=CFG['native_snr']['prior_calibration_sha256'],
          selected_zq=CFG['zq'],previous_profile_results=old['profile_results'],
          previous_proxy_gate_passed=old['proxy_gate_passed'],prior_only=True,victim_queries=0,created_utc=rt.utc()))
    for attempt in range(3):
        if (OUT/'candidate_seal.json').exists():break
        wait_cards(DEV)
        update('generating',batch_size=profile['batch_size'],devices=DEV,attempt=attempt+1,
               target_steps=CFG['native_snr']['steps'],method_slots=300)
        rt.run_comparison(CFG,OUT,DEV,CAP)
        if (OUT/'candidate_seal.json').exists(): break
        if rt._budget_ledger(OUT)['total_gpu_hours']>=CAP-.08:
            raise RuntimeError('Cumulative resource guard reached. Progress saved.')
        time.sleep(60)
    if not (OUT/'candidate_seal.json').exists(): raise RuntimeError('Generation paused with checkpoints')
    seal=rt.verify_candidate_seal(OUT,CFG)
    assert len(seal['entries'])==300
    for e in seal['entries']:
        if e['status']=='complete':
            item=read_json(OUT/e['result_path'])
            assert item['steps']==CFG['native_snr']['steps'][e['method']]
            assert item['gradient_evaluations_per_pair']==6000 and item['counters']['victim_queries']==0
            assert abs(item['snr_db']-item['snr_target_db'])<.0005 and item['linf']<=.0500001
    update('sealed',slots=len(seal['entries']),sha256=sha256(OUT/'candidate_seal.json'))
    for attempt in range(3):
        scores=OUT/'scoring/rows.jsonl'
        if scores.exists() and not any(json.loads(l)['missing_reason']=='scoring_not_completed' for l in scores.read_text().splitlines()):break
        while True:
            free=[]
            for dev in DEV:
                try:
                    if rt.device_inventory([dev])[0]['free_mib']>12500: free.append(dev)
                except RuntimeError:pass
            if free:break
            update('waiting_for_score_device')
            time.sleep(60)
        update('scoring',devices=free,attempt=attempt+1)
        rt.score(CFG,OUT,free,CAP)
    if not scores.exists() or any(json.loads(l)['missing_reason']=='scoring_not_completed' for l in scores.read_text().splitlines()):
        raise RuntimeError('Scoring incomplete, resume required')
    update('analysis')
    subprocess.run([sys.executable,'-B',str(BASE/'analyse_curve.py')],check=True,cwd=BASE)
    update('complete',gpu_hours=rt._budget_ledger(OUT)['total_gpu_hours'],figure='analysis/transfer_quality.pdf')
if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O so that all frozen input checks execute')
    if sys.argv[1:]==['--check-only']:
        check_inputs()
        print('PASS: inputs, target levels, models, and fixed prior calibration. No generation started.')
        sys.exit(0)
    if sys.argv[1:]:
        raise SystemExit('Use --check-only for preflight or no arguments to run and resume.')
    with (BASE/'pipeline.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:main()
        except BaseException as e:
            update('paused',reason=repr(e))
            traceback.print_exc()
            sys.exit(1)
