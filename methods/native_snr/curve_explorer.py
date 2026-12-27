"""Create a self-contained visual companion to the frozen figure."""
from pathlib import Path
import json,re
p=Path(__file__).resolve().parent/'analysis'
rows=json.loads((p/'summary.json').read_text())
svg=(p/'transfer_quality.svg').read_text()
svg=svg[svg.index('<svg '):]
coords=[float(x) for x in re.findall(r'<text [^>]* x="([0-9.]+)"[^>]*>n = \d+</text>',svg)]
assert len(coords)==len(rows)
def metrics(r,m):
    return f"""<section class="{m}"><div><b>{'Ref-MEPA' if m=='utlsa' else 'ZQ'}</b>　{r[m+'_hits']}/{r['n_pairs']}<strong>{r[m+'_rate_pct']:.1f}%</strong></div>
    <div>95% Wilson 区间<span>{r[m+'_ci_low']:.1f}–{r[m+'_ci_high']:.1f}%</span></div>
    <div>平均实测 SNR<span>{r[m+'_measured_db']:.6f} dB</span></div>
    <div>平均 STOI<span>{r[m+'_mean_stoi']:.3f}</span></div></section>"""
buttons=cards=areas=''
for i,(x,r) in enumerate(zip(coords,rows)):
    db=r["target_db"]
    buttons+=f'<button data-idx="{i}" aria-pressed="{str(i==1).lower()}">{db} dB</button>'
    areas+=f'<rect class="zone" data-idx="{i}" x="{x-31}" y="99" width="62" height="274" rx="4"><title>查看 {db} dB 配对详情</title></rect>'
    cards+=f"""<article {'' if i==1 else 'hidden'}><h2>{db} dB　·　{r['n_pairs']} 对<span>差 {r['difference_pp']:.1f} 个百分点</span></h2>
    {metrics(r,'utlsa')}{metrics(r,'zq')}
    <div class="cells"><div>两法均命中<span>{r['both']}</span></div><div>仅 Ref-MEPA 命中<span>{r['ref_only']}</span></div>
    <div>仅 ZQ 命中<span>{r['zq_only']}</span></div><div>两法均未命中<span>{r['neither']}</span></div></div>
    </article>"""
svg=svg.replace('</svg>',areas+'</svg>')
html="""<!doctype html><html lang="zh-CN"><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Ref-MEPA 与 ZQ · 迁移成功率与实测 SNR</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eff4f8;color:#172a40;font:15px/1.55 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1370px;margin:auto;padding:30px 3%}header{display:flex;align-items:baseline;justify-content:space-between;flex-wrap:wrap;gap:6px 20px;margin:0 0 16px}h1{font-size:clamp(21px,2.2vw,31px);margin:0}small{font-size:14px;color:#476079}
.panel{background:#fff;border:1px solid #dae4ed;border-radius:13px;display:grid;grid-template-columns:minmax(0,1fr) 368px;align-items:center;overflow:hidden}
svg{width:100%;height:auto;display:block}.zone{fill:transparent;cursor:pointer}.zone:hover{fill:#0a567912;stroke:#0a567936}
aside{border-left:1px solid #dde5ec;padding:19px 22px}h2{font-size:17px;margin:17px 0 9px}h2 span{font-weight:500;font-size:14px;color:#425b75}
nav{display:flex;gap:4px;margin-top:8px}button{flex:1;border:1px solid #dae4ed;background:white;color:#34516e;border-radius:5px;padding:7px 1px;cursor:pointer;font:inherit;font-size:14px;font-weight:600}
button[aria-pressed=true]{background:#173753;border-color:#173753;color:white}button:hover{border-color:#34516e}
section{padding:10px 13px;margin-bottom:9px;background:#f0f7fa;border-radius:7px;font-size:14px}
section>div:first-child{margin-bottom:4px}span,strong{float:right}b,strong{color:#006697;font-size:16px}.zq{background:#fcf3ed}.zq b,.zq strong{color:#ac421d}.cells{padding:3px 13px 0;font-size:14px}.cells span{font-weight:650}
footer{font-size:14px;color:#425b75}p{margin:12px 0}footer b{font-size:14px;color:#173753}
@media(max-width:1010px){.panel{grid-template-columns:1fr}aside{border-left:0;border-top:1px solid #dde5ec;padding:16px 5%}main{max-width:850px;padding:18px 2%}header,footer{padding:0 3%}}
@media(max-width:500px){header small{font-size:12px}h1{font-size:19px}aside{padding:12px 4%}section{padding:8px 10px}nav{gap:3px}}
</style><main><header><h1>Ref-MEPA 与 ZQ 整句成功率</h1><small>LibriSpeech dev-clean　·　30 人　·　Whisper large-v3</small></header>
<div class="panel"><div>"""+svg+"""</div><aside><small>点选曲线上的档位或下方按钮查看配对详情</small><nav>"""+buttons+"""</nav><div aria-live="polite">"""+cards+"""</div></aside></div>
<footer><p><b>如何读图</b>　横轴为实测平均 SNR，纵轴为归一化后整句匹配率。阴影为逐点 95% Wilson 区间。差值取 Ref-MEPA 减 ZQ。五档使用同一批说话人。</p>
<p><b>实验范围</b>　各档从头生成并约束 SNR，每条每档每法 6,000 次代理梯度，取末次完整更新。ZQ 为共享 Whisper 代理的适配版。相同 SNR 下，原语音可懂度指标 STOI 仍有差异。</p></footer></main>
<script>
const buttons = [...document.querySelectorAll('button')];
function selectLevel(i) {
 document.querySelectorAll('article').forEach((a,j)=>a.hidden=(i!==j));
 buttons.forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));
}
document.querySelectorAll('[data-idx]').forEach(el=>el.addEventListener('click',()=>selectLevel(Number(el.dataset.idx))));
</script></html>"""
(p/'explore.html').write_text(html,encoding='utf-8')
