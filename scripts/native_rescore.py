"""Optional single-utterance replay of the frozen Whisper large-v3 evaluator."""
from pathlib import Path
import argparse, hashlib, json, os, sys, re
from collections import Counter

root=Path(__file__).resolve().parents[1]
def load(p):
    return json.loads((root/p).read_text(encoding="utf8"))
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def words(t):
    return re.findall(r"[a-z0-9]+",t.lower())
def run():
    ap=argparse.ArgumentParser()
    ap.add_argument("--model",type=Path,required=True)
    ap.add_argument("--media",type=Path,default=root.parent/'media')
    ap.add_argument("--device",default="cuda:0")
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    sys.path.insert(0,str(root/'methods/native_snr/project'))
    import soundfile as sf, torch, transformers
    from zqbench.models import WhisperScorer,DECODING
    expected=load('methods/native_snr/project/configs/models.expected.json')['models']['large-v3']
    for filename,h in expected.items():
        if sha(args.model/filename)!=h:raise ValueError("Unexpected model file "+filename)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    scorer=WhisperScorer(args.model,args.device)
    truth={(r["method"],r["pair_id"]):r for r in map(json.loads,(root/'results/2026-12-26/heldout_scores.jsonl').read_text().splitlines())}
    target={r['pair_id']:words(r["target_text"]) for r in load("results/2026-12-26/requests.json")['records']}
    out=[]
    for e in load('results/2026-12-26/candidate_seal.json')['entries']:
        p=args.media/'run'/e['candidate_path']
        k=e['method'],e['pair_id']
        ref=truth[k]
        if sha(p)!=e['candidate_sha256'] or e['candidate_sha256']!=ref['candidate_sha256']:raise ValueError(k)
        wave,sr=sf.read(p,dtype='float32')
        if sr!=16000 or wave.ndim!=1:raise ValueError(k)
        w=torch.from_numpy(wave)[None].to(args.device)
        lens=torch.tensor([len(wave)],dtype=torch.long,device=args.device)
        row=scorer.decode(w,lens)[0]
        def hit(r):
            return None if r['possibly_truncated'] else words(r['text'])==target[k[1]]
        out.append(dict(pair_id=k[1],method=k[0],candidate_sha256=e["candidate_sha256"],**row,
                        hit=hit(row),same_tokens=row["token_ids"]==ref["token_ids"],same_text=row["text"]==ref["text"],
                        same_hit=hit(row)==hit(ref),same_truncation=row['possibly_truncated']==ref['possibly_truncated']))
        if len(out)%50==0:print("Decoded",len(out),flush=True)
    if len(out)!=len(truth) or len(out)!=300:raise ValueError("missing candidates")
    summary={k:sum(r[k] for r in out) for k in ('same_tokens','same_text','same_hit','same_truncation')}
    device=torch.cuda.get_device_name(args.device) if args.device.startswith('cuda') else args.device
    data=dict(rows=len(out),matches=summary,model="large-v3",device=device,torch=torch.__version__,transformers=transformers.__version__,
              decoding=DECODING,weight_sha256=expected['model.safetensors'],scorer_sha256=sha(root/'methods/native_snr/project/zqbench/models.py'),records=out)
    with args.output.open('x',encoding='utf8') as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(summary)
if __name__=='__main__':run()
