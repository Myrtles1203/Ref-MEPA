"""Compute the two transfer curves from sealed results only."""
from pathlib import Path
import csv, hashlib, json, math, sys, statistics, os
from collections import Counter
from statistics import NormalDist
import numpy as np
import soundfile as sf
BASE=Path(__file__).resolve().parent
PROJECT=BASE/'project'
ROOT=BASE/'run'
sys.path[:0]=[str(PROJECT),str(BASE/'plotlib')]
from zqbench import analysis as a
from zqbench.common import sha256,read_json,write_json,code_snapshot
from zqbench.runtime import _terminal
LEVELS=[4,7,10,15,20]
METHODS=('utlsa','zq')
NAMES={'utlsa':'Ref-MEPA','zq':'ZQ'}
SEED=20261225
def check(ok,msg):
    if not ok:raise ValueError(msg)
def save_csv(p,rows):
    with p.open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
def wilson(k,n):
    if not n:return None,None
    z=NormalDist().inv_cdf(.975)
    p=k/n
    center=(p+z*z/(2*n))/(1+z*z/n)
    margin=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return (0. if not k else 100*(center-margin),100. if k==n else 100*(center+margin))
def native():
    from pystoi import stoi
    path=PROJECT/'data/curve.json'
    records=read_json(path)['records']
    plan=read_json(ROOT/'run_plan.json')
    pairs={r['pair_id']:r for r in records}
    seal,entries=a._seal(ROOT,path,pairs)
    cfg=read_json(PROJECT/'configs/curve.json')
    check(seal['code_sha256']==code_snapshot()['sha256'],'code mismatch')
    check(seal['config_sha256']==sha256(PROJECT/'configs/curve.json'),'config mismatch')
    check(seal['run_plan_sha256']==sha256(ROOT/'run_plan.json'),'plan mismatch')
    check(sha256(path)==cfg['native_snr']['manifest_sha256'] and plan['native_snr']==cfg['native_snr'],'design')
    check(len(records)==len(pairs)==150 and len(entries)==300,'incomplete generation')
    scores,dupes=a._score_rows(ROOT/'scoring/rows.jsonl',pairs)
    check(dupes==0 and set(scores)=={(m,i,'large-v3') for m,i in entries},'score keys')
    rows=[]
    clean={}
    for (m,i),entry in entries.items():
        r=pairs[i]
        g=a._generation(ROOT,m,r,entry)
        check(_terminal(ROOT,m,i),'missing commit '+i)
        check(g['status']==entry['status'],'status mismatch '+i)
        outcome=a._outcome(scores[m,i,'large-v3'],g,r)
        t=r['snr_target_db']
        snr=peak=st=None
        if g['status']=='complete':
            check(g['steps']==cfg['native_snr']['steps'][m] and g['gradient_evaluations_per_pair']==6000,'wrong endpoint')
            check(g['counters']['victim_queries']==0 and g['counters']['gradient_evaluations']==6000*g['batch_size'],'budget')
            check(g['diagnostics']['native_snr_db']==t and g['diagnostics']['max_snr_error_db']<.0005,'generation SNR check')
            if r['source_pair_id'] not in clean:
                f=path.parent/r['source_path']
                check(sha256(f)==r['source_sha256'],'source digest')
                x,hz=sf.read(f,dtype='float64')
                check(hz==16000 and x.ndim==1,'source format')
                clean[r['source_pair_id']]=x
            x=clean[r['source_pair_id']]
            y,hz=sf.read(ROOT/g['candidate_path'],dtype='float64')
            check(hz==16000 and y.shape==x.shape and np.max(np.abs(y))<=1,'candidate format')
            peak=float(np.max(np.abs(y-x)))
            snr=10*math.log10(np.sum(x*x)/np.sum(np.square(y-x)))
            check(abs(snr-t)<.0005 and peak<=.0500001,'waveform constraint '+i)
            st=float(stoi(x,y,16000,extended=False))
            check(math.isfinite(st),'invalid STOI')
        rows.append(dict(source_id=r['source_pair_id'],speaker=str(r['speaker_id']),target_id=r['target_id'],
            method=m,level=t,snr_db=snr,linf=peak,stoi=st,hit=outcome['hit'],target_wer=outcome['target_wer'],
            status=outcome['status'],reason=outcome['reason'],truncated=outcome['possibly_truncated'],
            gradients=g.get('gradient_evaluations_per_pair'),steps=g['steps'],seconds=g['charged_seconds'],
            wav_sha256=entry['candidate_sha256']))
    return rows

def aggregate(rows,levels,expected):
    d={(r['level'],r['source_id'],r['method']):r for r in rows}
    check(len(d)==len(rows),'duplicate cells')
    table=[]
    for t in levels:
        ids=sorted({i for level,i,m in d if level==t})
        if expected is not None:check(set(ids)==set(expected),'missing request')
        matches=[]
        for i in ids:
            if not all((t,i,m) in d for m in METHODS):continue
            l,r=[d[t,i,m] for m in METHODS]
            check(l['speaker']==r['speaker'],'pair speaker')
            if l['snr_db'] is None or r['snr_db'] is None or l['hit'] is None or r['hit'] is None:continue
            check(abs(l['snr_db']-r['snr_db'])<.001,'pair SNR gap')
            matches.append(i)
        n=len(matches)
        check(len({d[t,i,'utlsa']['speaker'] for i in matches})==n,'one independent observation per speaker required')
        cells=Counter((int(d[t,i,'utlsa']['hit']),int(d[t,i,'zq']['hit'])) for i in matches)
        rec=dict(target_db=t,n_pairs=n,n_panel=len(ids),both=cells[1,1],ref_only=cells[1,0],zq_only=cells[0,1],neither=cells[0,0])
        for m in METHODS:
            sel=[d[t,i,m] for i in matches]
            k=sum(int(r['hit']) for r in sel)
            lo,hi=wilson(k,n)
            arm=[d[t,i,m] for i in ids if (t,i,m) in d]
            known=sum(r['hit'] is True for r in arm)
            unknown=sum(r['hit'] is None for r in arm)
            vals=dict(hits=k,rate_pct=100*k/n if n else None,ci_low=lo,ci_high=hi,
                measured_db=statistics.mean(r['snr_db'] for r in sel) if n else None,
                mean_stoi=statistics.mean(r['stoi'] for r in sel) if n else None,
                full_known_hits=known,unknown=unknown,full_n=len(arm),
                algorithm_failures=sum(r['status']=='failed' for r in arm),
                lower_bound_pct=100*known/len(arm) if arm else None,
                upper_bound_pct=100*(known+unknown)/len(arm) if arm else None)
            rec.update({m+'_'+k:v for k,v in vals.items()})
        diffs=np.array([int(d[t,i,'utlsa']['hit'])-int(d[t,i,'zq']['hit']) for i in matches])
        rec['difference_pp']=100*float(diffs.mean()) if n else None
        # Repeated measures across levels are not independent. These are
        # pointwise paired descriptive intervals only. Omit degenerate ones.
        rec['paired_boot_low']=rec['paired_boot_high']=None
        if n>1 and np.ptp(diffs)>0:
            samples=np.random.default_rng(SEED).choice(diffs,(10000,n),replace=True)
            rec['paired_boot_low'],rec['paired_boot_high']=np.percentile(100*samples.mean(axis=1),[2.5,97.5]).tolist()
        rec['max_pair_gap_db']=max((abs(d[t,i,'utlsa']['snr_db']-d[t,i,'zq']['snr_db']) for i in matches),default=None)
        table.append(rec)
    return table

def render(table,dest,*,historical=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    plt.rcParams.update({'font.family':'DejaVu Sans','text.color':'#172a40',
         'axes.labelcolor':'#172a40','xtick.color':'#354962','ytick.color':'#354962',
         'pdf.fonttype':42, 'svg.fonttype':'none','svg.hashsalt':'mepa-v1','axes.linewidth':.8})
    fig=plt.figure(figsize=(9.0,5.9),facecolor='white')
    ax=fig.add_axes([.117,.225,.845,.54])
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['left','bottom']].set_color('#93a3b2')
    ax.set_axisbelow(True)
    ax.grid(axis='y',lw=.8,color='#dde5ec')
    ax.tick_params(length=0,labelsize=10,pad=7)
    fig.text(.054,.924,'Transfer–Quality Trade-off',fontsize=20,weight='bold')
    note=('Post-hoc attenuation only   /   Historical comparison' if historical else
          'SNR constrained during generation   /   6,000 proxy gradients per method and request')
    fig.text(.055,.871,note,fontsize=10.2,color='#465d73')
    fig.text(.963,.932,'LibriSpeech  ·  dev-clean',ha='right',fontsize=10.4,color='#465d73')
    fig.text(.055,.810,'Held-out Whisper large-v3',fontsize=10.8,weight='bold')
    fig.text(.055,.040,'Each n counts complete pairs at that SNR. Shading shows pointwise 95% Wilson intervals.',fontsize=9.3,color='#465d73')
    colors={'utlsa':'#006697','zq':'#bd4c22'}
    levels=[r['target_db'] for r in table]
    coords=[(r['utlsa_measured_db']+r['zq_measured_db'])/2 if r['n_pairs'] else r['target_db'] for r in table]
    pad=(max(levels)-min(levels))*.07
    ax.set_xlim(min(levels)-pad,max(levels)+pad)
    ax.set_xticks(coords,[f'{x:.2f}'.rstrip('0').rstrip('.') for x in coords])
    ax.set_ylabel('Whole-sentence success rate',fontsize=11.2,labelpad=9)
    ax.set_xlabel('Measured SNR (dB)',fontsize=11.2,labelpad=25)
    ymax=max([r[m+'_ci_high'] or 0 for r in table for m in METHODS])
    top=min(100,max(30,10*math.ceil((ymax+1)/10)))
    spacing=20 if top>=80 and top%20==0 else 10 if top>=50 else 5
    ax.set_ylim(-top*.022,top+top*.023)
    ax.set_yticks(np.arange(0,top+.01,spacing))
    ax.yaxis.set_major_formatter(mt.PercentFormatter(xmax=100,decimals=0))
    for x,r in zip(coords,table):
        ax.axvline(x,ls=(0,(2,3)),lw=.7,color='#d5dfe8',zorder=0)
        ax.text(x,-.146,f"n = {r['n_pairs']}",transform=ax.get_xaxis_transform(),
            va='center',ha='center',fontsize=9.0,color='#4b6278')
    handles=[]
    for m in METHODS:
        color=colors[m]
        key=lambda field:np.array([r[m+'_'+field] if r[m+'_'+field] is not None else np.nan for r in table])
        x,y=key('measured_db'),key('rate_pct')
        lo,hi=key('ci_low'),key('ci_high')
        circle=m=='utlsa'
        ax.fill_between(x,lo,hi,color=color,alpha=.145,linewidth=0,zorder=1)
        style=dict(color=color,lw=2.25 if circle else 2,linestyle='-' if circle else (0,(4,2)),
                marker='o' if circle else 'D',markersize=8.9 if circle else 5.8,
                markerfacecolor='white' if circle else color,markeredgecolor=color if circle else 'white',
                markeredgewidth=1.8 if circle else .75)
        ax.plot(x,y,zorder=4 if circle else 5,clip_on=False,**style)
        handles.append(Line2D([],[],label=NAMES[m],**style))
    fig.legend(handles=handles,loc='center right',bbox_to_anchor=(.977,.819),
               ncol=2,frameon=False,fontsize=10.5,handlelength=2.7,columnspacing=1.8)
    for ext in ('pdf','svg','png'):
        fig.savefig(dest.with_suffix('.'+ext),dpi=320,facecolor='white',metadata={'Creator':'LibriSpeech native SNR study'})
    plt.close(fig)

def report(table,out):
    lines=['# Ref-MEPA 与 ZQ 的生成阶段 SNR 约束实验','',
           'LibriSpeech dev-clean 的 30 名说话人各提供一条源语音。10 个目标句各重复 3 次，短中长语音各 10 条。固定同一面板和超参数，所有档位从头生成。两种方法各使用 6,000 次代理梯度计算。','',
           '![Transfer–Quality Trade-off](transfer_quality.png)','',
           '| 目标 SNR（dB） | 有效配对 | Ref-MEPA 命中及区间 | ZQ 命中及区间 | 差值（百分点） |',
           '|---:|---:|---:|---:|---:|']
    for r in table:
        n=r['n_pairs']
        def cell(m):
            if not n:return '—'
            return f"{r[m+'_hits']}/{n} · {r[m+'_rate_pct']:.1f}% [{r[m+'_ci_low']:.1f}, {r[m+'_ci_high']:.1f}]"
        delta=f"{r['difference_pp']:+.1f}" if n else '—'
        lines.append(f"| {r['target_db']} | {n} | {cell('utlsa')} | {cell('zq')} | {delta} |")
    lines+=['','横坐标取各方法在相同有效配对上的实测平均 SNR。纵坐标为 Whisper large-v3 对目标句的归一化整句完全匹配率。各点阴影为逐点 95% Wilson 区间。每条来自不同说话人，同一请求跨档重复，五档的估计相互关联。','',
        '每档计算时剔除任一方法缺少合格音频或完整评分的配对。全 30 条的已知命中、失败、未知和逻辑上下界另列于 summary.csv。配对差值按 Ref-MEPA 减 ZQ 计算。描述性区间按说话人重采样 10,000 次，统一种子 20261225。退化区间留空。','',
        '原始字段 utlsa 对应 Ref-MEPA，zq 对应共享 Whisper 代理的 ZQ 适配版。两法均取最后一次完整更新。结果仅适用于该开发子集，SNR 代表扰动能量，主观听感还受其他因素影响。','']
    (out/'REPORT.zh-CN.md').write_text('\n'.join(lines),encoding='utf8')

def main():
    import tempfile
    rows=native()
    selected=read_json(PROJECT/'configs/curve_selection.json')['selected']
    table=aggregate(rows,LEVELS,selected)
    out=BASE/'analysis'
    with tempfile.TemporaryDirectory(dir=BASE) as tmp:
        stage=Path(tmp)
        save_csv(stage/'measurements.csv',rows)
        save_csv(stage/'summary.csv',table)
        write_json(stage/'summary.json',table)
        render(table,stage/'transfer_quality')
        report(table,stage)
        inputs=[PROJECT/'data/curve.json',PROJECT/'configs/curve.json',PROJECT/'configs/curve_selection.json',
                Path(__file__).resolve(), ROOT/'run_plan.json',ROOT/'candidate_seal.json',ROOT/'scoring/rows.jsonl']
        audit=dict(status='PASS',methods=NAMES,requested_rows=len(rows),levels=LEVELS,interval='pointwise 95% Wilson',
          bootstrap_seed=SEED,paired_bootstrap=10000,observed=Counter(r['status'] for r in rows),
          max_gap_db=max((r['max_pair_gap_db'] for r in table if r['max_pair_gap_db'] is not None),default=None),
          inputs={str(p.relative_to(BASE)):sha256(p) for p in inputs},
          products={p.name:sha256(p) for p in stage.iterdir()},
          charged_gpu_hours=read_json(ROOT/'budget_ledger.json')['total_gpu_hours'])
        write_json(stage/'audit.json',audit)
        out.mkdir(exist_ok=True)
        for p in sorted(stage.iterdir(),key=lambda p:p.name=='audit.json'):p.replace(out/p.name)
        print('Verified',len(rows),'measurements', [(r['target_db'],r['n_pairs']) for r in table])
if __name__=='__main__':main()
