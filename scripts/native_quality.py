"""Independently recompute SNR, L-infinity, STOI and bootstrap intervals on CPU."""
import argparse,csv,hashlib,json,math
from pathlib import Path
import numpy as np
import soundfile as sf
from pystoi import stoi

ROOT=Path(__file__).resolve().parents[1]
def table(name):
    with (ROOT/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))
def verify_files(base):
    for line in (base/'SHA256SUMS').read_text().splitlines():
        expected,rel=line.split('  ',1)
        if hashlib.sha256((base/rel).read_bytes()).hexdigest()!=expected:raise ValueError(rel)
def run():
    p=argparse.ArgumentParser()
    p.add_argument("--media",type=Path,default=ROOT.parent/"media")
    p.add_argument("--export",type=Path)
    args=p.parse_args()
    if args.export and args.export.exists():raise FileExistsError(args.export)
    media=args.media
    verify_files(media)
    if (media/"audio_index.csv").read_bytes()!=(ROOT/"results/2026-12-26/audio_index.csv").read_bytes():raise ValueError("index mismatch")
    measurements=table("results/2026-12-26/measurements.csv")
    entries={(r["source_id"],int(r["level"]),r["method"]):r for r in measurements}
    records={r["pair_id"]:r for r in json.loads((ROOT/"results/2026-12-26/requests.json").read_text())["records"]}
    if len(measurements)!=300 or len(entries)!=300:raise ValueError("measurement count")
    seen=set()
    result=[]
    for item in table("results/2026-12-26/audio_index.csv"):
        idx=item["source_id"],int(item["snr_target_db"]),item["method"]
        ref=entries[idx]
        r=records[item["pair_id"]]
        if idx in seen or idx[:2]!=(r['source_pair_id'],r['snr_target_db']):raise ValueError(idx)
        seen.add(idx)
        for k,expected in [('source',r['source_sha256']),('target_audio',r['target_audio_sha256']),('candidate',ref['wav_sha256'])]:
            f=media/item[k+"_path"]
            if hashlib.sha256(f.read_bytes()).hexdigest()!=expected or item[k+"_sha256"]!=expected:raise ValueError(f)
        x,fx=sf.read(media/item["source_path"],dtype="float64")
        y,fy=sf.read(media/item["candidate_path"],dtype="float64")
        if fx!=16000 or fy!=16000 or x.ndim!=1 or x.shape!=y.shape or np.max(abs(y))>1:raise ValueError(idx)
        dx=y-x
        snr=10*math.log10(float(x@x)/float(dx@dx))
        linf=float(abs(dx).max())
        score=float(stoi(x,y,fx,extended=False))
        if not all(math.isclose(val,float(ref[key]),abs_tol=1e-7,rel_tol=0) for key,val in [('snr_db',snr),('linf',linf),('stoi',score)]):raise ValueError(idx)
        if linf>.0500001 or abs(snr-idx[1])>=.0005:raise ValueError(idx)
        result.append(dict(pair_id=item["pair_id"],method=idx[2],snr_db=snr,linf=linf,stoi=score,abs_error_db=abs(snr-idx[1]),samples=len(x),status="PASS"))
    if seen!=set(entries):raise ValueError("missing audio")
    rows=json.loads((ROOT/"results/2026-12-26/summary.json").read_text())
    for summary in rows:
        t=summary["target_db"]
        ids=sorted({i for i,level,m in seen if level==t})
        diffs=np.array([int(entries[i,t,'utlsa']['hit']=='True')-int(entries[i,t,'zq']['hit']=='True') for i in ids])
        saved=summary['paired_boot_low'],summary['paired_boot_high']
        if np.ptp(diffs)==0:
            if saved!=(None,None):raise ValueError(t)
        else:
            boot=np.random.default_rng(20261225).choice(diffs,(10000,len(ids)),replace=True)
            if not np.allclose(np.percentile(100*boot.mean(axis=1),[2.5,97.5]),saved,rtol=0,atol=1e-9):raise ValueError(t)
    if args.export:
        with args.export.open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=result[0]);writer.writeheader();writer.writerows(result)
    print("PASS",len(result),"WAV comparisons and five paired bootstrap checks. Maximum absolute SNR error",max(r['abs_error_db'] for r in result))
if __name__=="__main__":run()
