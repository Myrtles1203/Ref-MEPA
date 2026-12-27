"""Use only source energy, speaker, target and duration. No past outcomes."""
from pathlib import Path
import json,hashlib,collections
import soundfile as sf
import numpy as np
from scipy.optimize import milp,LinearConstraint,Bounds
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'data/manifest.json'
SEED=20261225
LEVELS=[4,7,10,15,20]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,data):
    raw=json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if p.exists() and p.read_text()!=raw: raise ValueError(f'Changed freeze {p}')
    p.write_text(raw)
def build():
    pool=json.loads(SOURCE.read_text())['records']
    assert len(pool)==100 and sha(SOURCE)=='7deb969ab8973221d910bd0475107779cd91793891efff772cb1425b0fff65c1'
    floor={}
    for r in pool:
        path=SOURCE.parent/r['source_path']
        assert sha(path)==r['source_sha256']
        x,sr=sf.read(path,dtype='float64')
        assert sr==16000 and x.ndim==1 and np.max(np.abs(x))<=1
        floor[r['pair_id']]=float(10*np.log10(np.sum(x**2)/np.sum(np.minimum(0.05,1-np.abs(x))**2)))
    # Require 1 dB of headroom even using the conservative symmetric residual cap.
    eligible=[r for r in pool if floor[r['pair_id']]<=min(LEVELS)-1]
    constraints=[]
    for field,lo,hi in [('speaker_id',0,1),('stratum',10,10),('target_id',3,3)]:
        labels=sorted(set(r[field] for r in pool))
        A=np.array([[r[field]==v for r in eligible] for v in labels],dtype=float)
        constraints.append(LinearConstraint(A,lo,hi))
    weights=np.random.default_rng(SEED).uniform(size=len(eligible))
    sol=milp(c=weights,integrality=1,bounds=Bounds(0,1),constraints=constraints)
    if not sol.success: raise RuntimeError(sol.message)
    selected=[r for r,keep in zip(eligible,sol.x) if keep>.5]
    assert len(selected)==len({r['speaker_id'] for r in selected})==30
    assert sorted(collections.Counter(r['stratum'] for r in selected).values())==[10]*3
    assert sorted(collections.Counter(r['target_id'] for r in selected).values())==[3]*10
    design=dict(seed=SEED,levels=LEVELS,parent_manifest_sha256=sha(SOURCE),eligible=len(eligible),
        margin_db=1,source_floor_db=floor,selected=[r['pair_id'] for r in selected],
        constraints=dict(speakers=30,per_target=3,per_stratum=10),selection_script=sha(Path(__file__)))
    save(ROOT/'configs/curve_selection.json',design)
    # One id per level, repeated source id retained for paired inference.
    rows=[]
    for t in LEVELS:
        for r in selected:
            name=r['pair_id']+f'-snr{t:02d}'
            rows.append(dict(r,source_pair_id=r['pair_id'],pair_id=name,id=name,snr_target_db=t))
    save(ROOT/'data/curve.json',dict(records=rows,record_count=len(rows),selection_sha256=sha(ROOT/'configs/curve_selection.json')))
    print('eligible',len(eligible),'selected',len(selected),'slots',len(rows)*2,
          'max conservative floor',max(floor[r['pair_id']] for r in selected))
    print('manifest SHA',sha(ROOT/'data/curve.json'))
if __name__=='__main__': build()
