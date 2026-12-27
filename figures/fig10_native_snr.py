"""Draw the published figure from summary.json. No models or audio required."""
import argparse, json, math
from pathlib import Path
import numpy as np
METHODS=('utlsa','zq')
NAMES={'utlsa':'Ref-MEPA','zq':'ZQ'}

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


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    table=json.loads((Path(__file__).resolve().parents[1]/"results/2026-12-26/summary.json").read_text())
    render(table,args.output/"transfer_quality")
