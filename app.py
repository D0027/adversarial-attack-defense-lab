"""
Adversarial Attack & Defense Lab  (v2 · mission-control UI)
===========================================================
Add noise you can't see, watch an image classifier change its mind, then see how
adversarial training makes it resist. Live FGSM / PGD attacks on CPU.

Run:  streamlit run app.py
"""
from __future__ import annotations

import base64
import html
import io
import json
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from PIL import Image

st.set_page_config(page_title="Adversarial Attack & Defense Lab", page_icon="🛡️",
                   layout="wide", initial_sidebar_state="expanded")

from lab import core  # noqa: E402

ATK, DEF, BLUE, GOLD, VIO, INK, MUTED = "#FF4D6D", "#34D399", "#60A5FA", "#F5C518", "#A78BFA", "#E8ECF4", "#8B95A9"
GRID = list(core.FLIP_GRID)
SWEEP = [0, 1, 2, 3, 4, 6, 8, 12, 16]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,700;9..144,800&family=Inter:wght@400;500;600;700&display=swap');
@property --ang{syntax:'<angle>';inherits:false;initial-value:0deg}
@property --ta{syntax:'<integer>';inherits:false;initial-value:0}
@property --tb{syntax:'<integer>';inherits:false;initial-value:0}
:root{--atk:#FF4D6D;--def:#34D399;--blue:#60A5FA;--gold:#F5C518;--vio:#A78BFA;--ink:#EEF1F8;--mute:#8B95A9;
 --glass:rgba(255,255,255,.04);--line:rgba(255,255,255,.09);--ease:cubic-bezier(.2,.8,.2,1)}
.stApp{font-family:'Inter',system-ui,sans-serif;color:var(--ink);background:#06080F}
.stApp::before{content:"";position:fixed;inset:-25%;z-index:0;pointer-events:none;filter:blur(50px);
 background:radial-gradient(520px 420px at 12% 8%,rgba(255,77,109,.14),transparent 70%),
 radial-gradient(560px 460px at 90% 6%,rgba(96,165,250,.13),transparent 70%),
 radial-gradient(640px 520px at 50% 105%,rgba(52,211,153,.10),transparent 70%);animation:haze 26s ease-in-out infinite alternate}
.stApp::after{content:"";position:fixed;inset:0;z-index:0;pointer-events:none;opacity:.05;mix-blend-mode:overlay;
 background-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='160' height='160'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='.9' numOctaves='2'/></filter><rect width='100%' height='100%' filter='url(%23n)'/></svg>")}
@keyframes haze{to{transform:translate3d(4%,3%,0) scale(1.08)}}
header[data-testid="stHeader"]{background:transparent}
#MainMenu,footer{visibility:hidden}
.block-container{position:relative;z-index:1;padding-top:1.2rem;padding-bottom:3rem;max-width:1280px}
section[data-testid="stSidebar"]{z-index:2;background:linear-gradient(180deg,rgba(14,20,36,.92),rgba(8,11,20,.96));border-right:1px solid var(--line)}
::selection{background:rgba(255,77,109,.35)}
::-webkit-scrollbar{width:9px;height:9px}::-webkit-scrollbar-thumb{background:rgba(255,255,255,.14);border-radius:9px}
h1,h2,h3,h4{letter-spacing:-.015em}
div[data-testid="stElementContainer"]{animation:rise .6s var(--ease) both}
iframe{border:0!important;border-radius:18px;color-scheme:normal}
@keyframes rise{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:none}}
@keyframes pop{0%{opacity:0;transform:scale(.94)}60%{transform:scale(1.02)}100%{opacity:1;transform:none}}
@keyframes shake{20%{transform:translateX(-6px)}40%{transform:translateX(5px)}60%{transform:translateX(-3px)}80%{transform:translateX(2px)}}

.hero{position:relative;overflow:hidden;padding:38px 36px 32px;border-radius:26px;margin-bottom:12px;isolation:isolate;
 background:linear-gradient(135deg,rgba(255,77,109,.10),rgba(96,165,250,.06) 55%,rgba(52,211,153,.09)),rgba(10,14,24,.72);box-shadow:0 30px 80px rgba(0,0,0,.5)}
.hero::before{content:"";position:absolute;inset:0;border-radius:inherit;padding:1.5px;z-index:2;pointer-events:none;
 background:conic-gradient(from var(--ang),transparent 0 62%,var(--atk),var(--blue),var(--def),transparent);
 -webkit-mask:linear-gradient(#000 0 0) content-box,linear-gradient(#000 0 0);-webkit-mask-composite:xor;
 mask:linear-gradient(#000 0 0) content-box exclude,linear-gradient(#000 0 0);animation:spin 7s linear infinite}
@keyframes spin{to{--ang:360deg}}
.hero .scan{position:absolute;left:0;right:0;height:90px;z-index:0;pointer-events:none;top:-90px;
 background:linear-gradient(180deg,transparent,rgba(255,77,109,.10),transparent);animation:scan 5s linear infinite}
@keyframes scan{to{top:110%}}
.hero .eyebrow{position:relative;z-index:3;font-size:.82rem;color:var(--atk);font-weight:600;letter-spacing:.04em}
.hero h1{position:relative;z-index:3;margin:.3rem 0 .5rem;font-family:'Fraunces',Georgia,serif;font-weight:800;
 font-size:clamp(2rem,4.4vw,3.1rem);line-height:1.05;color:#fff}
.glitch::before,.glitch::after{content:attr(data-t);position:absolute;inset:0;pointer-events:none;opacity:0;mix-blend-mode:screen}
.glitch::before{color:var(--atk);animation:gl1 7s infinite steps(1)}
.glitch::after{color:var(--blue);animation:gl2 7s infinite steps(1)}
@keyframes gl1{0%,90%,100%{opacity:0}91%{opacity:.85;transform:translate(-3px,1px);clip-path:inset(10% 0 60% 0)}94%{opacity:.85;transform:translate(3px,-1px);clip-path:inset(55% 0 15% 0)}97%{opacity:0}}
@keyframes gl2{0%,91%,100%{opacity:0}92%{opacity:.85;transform:translate(3px,-1px);clip-path:inset(60% 0 10% 0)}95%{opacity:.85;transform:translate(-3px,1px);clip-path:inset(15% 0 55% 0)}98%{opacity:0}}
.hero p{position:relative;z-index:3;margin:0;color:#B9C2D6;font-size:1.04rem;max-width:720px;line-height:1.6}
.hero:after{content:"🛡️";position:absolute;right:30px;top:18px;font-size:112px;opacity:.07;z-index:1;animation:bob 7s ease-in-out infinite}
@keyframes bob{50%{transform:translateY(-8px) rotate(-6deg)}}

.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin:12px 0 14px}
.kpi,.card{position:relative;padding:16px 18px;border-radius:18px;background:var(--glass);border:1px solid var(--line);backdrop-filter:blur(8px);
 transition:transform .35s var(--ease),border-color .35s,box-shadow .35s}
.kpi:hover,.card:hover{transform:translateY(-4px);border-color:rgba(255,255,255,.22);box-shadow:0 14px 40px rgba(0,0,0,.4)}
.kpi .v{font-size:1.8rem;font-weight:700;color:#fff;line-height:1.15;font-variant-numeric:tabular-nums}
.kpi .l{font-size:.82rem;color:var(--mute);font-weight:500;margin-top:3px}
.kpi .s{font-size:.8rem;margin-top:3px;font-weight:600;color:var(--gold)}
.kpi.bad .v{color:var(--atk)}.kpi.good .v{color:var(--def)}
.cu{display:inline-block;animation:cu 1.7s .25s var(--ease) both;counter-reset:a var(--ta) b var(--tb)}
.cu0::before{content:counter(a) var(--suf)}
.cu1::before{content:counter(a) "." counter(b) var(--suf)}
@keyframes cu{from{--ta:0;--tb:0}}
.card h4{margin:0 0 6px;font-size:1rem;font-weight:700}
.card p,.card li{color:#B9C2D6;font-size:.93rem;line-height:1.6}
.muted{color:var(--mute);font-size:.85rem}

.marq{overflow:hidden;margin:0 0 16px;-webkit-mask-image:linear-gradient(90deg,transparent,#000 7%,#000 93%,transparent);mask-image:linear-gradient(90deg,transparent,#000 7%,#000 93%,transparent)}
.marq .tr{display:flex;gap:10px;width:max-content;animation:marq 60s linear infinite}
.marq:hover .tr{animation-play-state:paused}
.marq .it{display:flex;align-items:center;gap:8px;padding:7px 14px;border-radius:999px;font-size:.82rem;color:#C9D1E2;background:var(--glass);border:1px solid var(--line);white-space:nowrap;font-variant-numeric:tabular-nums}
.marq .it i{width:8px;height:8px;border-radius:50%;background:currentColor;box-shadow:0 0 10px currentColor}
@keyframes marq{to{transform:translateX(-50%)}}

.banner{padding:12px 16px;border-radius:14px;font-weight:700;margin-bottom:10px;animation:pop .5s var(--ease) both}
.banner.bad{background:rgba(255,77,109,.12);border:1px solid rgba(255,77,109,.5);color:var(--atk);animation:pop .5s var(--ease) both,shake .5s .1s}
.banner.good{background:rgba(52,211,153,.12);border:1px solid rgba(52,211,153,.5);color:var(--def)}
.panel{position:relative;padding:16px 18px;border-radius:18px;background:var(--glass);border:1px solid var(--line);transition:transform .3s var(--ease),border-color .3s}
.panel:hover{transform:translateY(-3px);border-color:rgba(255,255,255,.2)}
.panel::before,.panel::after{content:"";position:absolute;width:14px;height:14px;border:2px solid rgba(255,255,255,.35);pointer-events:none}
.panel::before{top:8px;left:8px;border-right:0;border-bottom:0;border-radius:6px 0 0 0}
.panel::after{bottom:8px;right:8px;border-left:0;border-top:0;border-radius:0 0 6px 0}
.panel h4{margin:0 0 10px;font-size:1.02rem}
.pr{display:grid;grid-template-columns:92px 1fr 44px;gap:10px;align-items:center;font-size:.86rem;margin:6px 0;color:#C9D1E2}
.pr b{text-align:right;font-variant-numeric:tabular-nums}
.meter{height:7px;border-radius:99px;background:rgba(255,255,255,.08);overflow:hidden}
.meter i{display:block;height:100%;border-radius:inherit;transform-origin:left;animation:grow .9s var(--ease) both}
@keyframes grow{from{transform:scaleX(0)}}
.chip{display:inline-block;padding:4px 12px;border-radius:999px;font-size:.78rem;font-weight:600;margin:6px 6px 0 0;border:1px solid rgba(255,255,255,.14);background:rgba(255,255,255,.05);color:#D5DBE8}
.chip.g{color:var(--def);border-color:rgba(52,211,153,.45);background:rgba(52,211,153,.10)}
.chip.r{color:var(--atk);border-color:rgba(255,77,109,.45);background:rgba(255,77,109,.10)}
.chip.b{color:var(--blue);border-color:rgba(96,165,250,.45);background:rgba(96,165,250,.10)}
.flow{display:flex;flex-wrap:wrap;gap:10px;margin:6px 0 14px}
.step{flex:1 1 150px;padding:14px;border-radius:14px;background:var(--glass);border:1px solid var(--line);transition:transform .3s var(--ease),border-color .3s}
.step:hover{transform:translateY(-4px);border-color:rgba(255,77,109,.5)}
.step b{display:block;color:var(--atk);font-size:.82rem;margin-bottom:4px}
.step span{color:#C5CCDB;font-size:.88rem}

div[data-baseweb="tab-list"]{gap:4px;padding:6px;border-radius:16px;background:var(--glass);border:1px solid var(--line);overflow-x:auto}
div[data-baseweb="tab-border"],div[data-baseweb="tab-highlight"]{display:none}
button[data-baseweb="tab"]{border-radius:11px;padding:9px 15px;font-weight:600;color:var(--mute);transition:all .25s var(--ease)}
button[data-baseweb="tab"]:hover{color:#fff;background:rgba(255,255,255,.06)}
button[data-baseweb="tab"][aria-selected="true"]{color:#fff;background:linear-gradient(135deg,#FF4D6D,#C026D3);box-shadow:0 6px 20px rgba(255,77,109,.3)}
div[data-baseweb="tab-panel"]{animation:rise .5s var(--ease) both}
.stButton>button{position:relative;overflow:hidden;border-radius:12px;font-weight:600;border:1px solid var(--line);background:var(--glass);transition:transform .25s var(--ease),border-color .25s,box-shadow .25s}
.stButton>button::after{content:"";position:absolute;top:0;left:-120%;width:60%;height:100%;background:linear-gradient(100deg,transparent,rgba(255,255,255,.2),transparent);transform:skewX(-20deg);transition:left .6s var(--ease)}
.stButton>button:hover::after{left:140%}
.stButton>button:hover{border-color:var(--atk);color:var(--atk);transform:translateY(-2px);box-shadow:0 10px 26px rgba(255,77,109,.15)}
button[kind="primary"]{background:linear-gradient(120deg,#FF4D6D,#C026D3,#FF4D6D)!important;background-size:250% 100%!important;color:#fff!important;border:0!important;animation:sheen 6s linear infinite}
@keyframes sheen{to{background-position:250% 0}}
div[data-testid="stMetric"]{padding:14px 16px;border-radius:16px;background:var(--glass);border:1px solid var(--line)}
.stPlotlyChart{border-radius:18px;background:rgba(255,255,255,.02);border:1px solid var(--line);padding:6px}
div[data-testid="stImage"] img{border-radius:14px;image-rendering:pixelated}
div[data-testid="stDataFrame"]{border-radius:14px;overflow:hidden;border:1px solid var(--line)}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation-duration:.001s!important;animation-iteration-count:1!important;transition-duration:.001s!important}}
@media (max-width:640px){.hero{padding:30px 20px}.hero:after{display:none}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────────
# Embedded widgets (plain JS, no external dependencies)
# ──────────────────────────────────────────────────────────────────────────────
STRIP_HTML = """
<style>html,body{margin:0;background:transparent;overflow:hidden}
.box{border-radius:18px;border:1px solid rgba(255,255,255,.10);background:linear-gradient(135deg,rgba(255,255,255,.05),rgba(255,255,255,.02));overflow:hidden}
canvas{width:100%;height:190px;display:block}</style>
<div class="box"><canvas id="c"></canvas></div>
<script>
const c=document.getElementById('c'),ctx=c.getContext('2d');let W=0,H=0;const dpr=Math.min(2,window.devicePixelRatio||1);
function size(){W=c.clientWidth;H=c.clientHeight;c.width=W*dpr;c.height=H*dpr;ctx.setTransform(dpr,0,0,dpr,0,0)}
size();addEventListener('resize',size);
const GX=64,GY=32,scene=[];
function mix(a,b,t){return a.map((v,i)=>v+(b[i]-v)*t)}
for(let j=0;j<GY;j++)for(let i=0;i<GX;i++){const x=i/GX,y=j/GY,ridge=.42+.14*Math.sin(5.5*x+.6)+.07*Math.sin(14*x+1.7);let col;
 if(y>.78)col=mix([24,70,120],[10,40,90],(y-.78)/.22);
 else if(y>ridge)col=(y<ridge+.07)?[235,242,250]:mix([96,110,130],[60,70,92],Math.min(1,(y-ridge)/.35));
 else col=mix([16,28,70],[120,170,220],y/ridge);scene.push(col)}
const ease=t=>t<.5?2*t*t:1-Math.pow(-2*t+2,2)/2,cl=v=>Math.max(0,Math.min(255,v|0));
function rr(x,y,w,h,r){ctx.beginPath();ctx.moveTo(x+r,y);ctx.arcTo(x+w,y,x+w,y+h,r);ctx.arcTo(x+w,y+h,x,y+h,r);ctx.arcTo(x,y+h,x,y,r);ctx.arcTo(x,y,x+w,y,r);ctx.closePath()}
function hud(x,y,w,name,th,eps){const p=1/(1+Math.exp((eps-th)*1.5)),hold=p>=.5,conf=hold?p:1-p,lab=hold?'glacier':'street',col=hold?'#34D399':'#FF4D6D';
 ctx.fillStyle='rgba(255,255,255,.06)';rr(x,y,w,52,12);ctx.fill();ctx.strokeStyle=hold?'rgba(52,211,153,.35)':'rgba(255,77,109,.5)';ctx.lineWidth=1;rr(x,y,w,52,12);ctx.stroke();
 ctx.font='700 11px Inter,system-ui,sans-serif';ctx.fillStyle='#8B95A9';ctx.fillText(name,x+14,y+18);
 ctx.font='700 15px Inter,system-ui,sans-serif';ctx.fillStyle=col;ctx.fillText((hold?'\\u{1F6E1} ':'\\u{1F4A5} ')+lab+'  '+Math.round(conf*100)+'%',x+14,y+39);
 const bw=Math.min(120,w*.3),bx=x+w-bw-14;ctx.fillStyle='rgba(255,255,255,.09)';rr(bx,y+24,bw,8,4);ctx.fill();ctx.fillStyle=col;rr(bx,y+24,Math.max(6,bw*conf),8,4);ctx.fill()}
function frame(ts){const T=(ts/1000)%10,e=T<5?ease(T/5):ease(1-(T-5)/5),eps=e*8;ctx.clearRect(0,0,W,H);
 const gw=Math.min(W*.46,H*1.9),cell=gw/GX,gh=cell*GY,ox=14,oy=(H-gh)/2,amp=e*75;
 for(let j=0;j<GY;j++)for(let i=0;i<GX;i++){const k=scene[j*GX+i];ctx.fillStyle='rgb('+cl(k[0]+(Math.random()-.5)*2*amp)+','+cl(k[1]+(Math.random()-.5)*2*amp)+','+cl(k[2]+(Math.random()-.5)*2*amp)+')';ctx.fillRect(ox+i*cell,oy+j*cell,cell+.6,cell+.6)}
 const sx=ox+((ts/1800)%1)*gw;ctx.fillStyle='rgba(255,255,255,.08)';ctx.fillRect(sx,oy,3,gh);
 ctx.strokeStyle='rgba(255,255,255,.25)';ctx.lineWidth=1;rr(ox-.5,oy-.5,gw+1,gh+1,6);ctx.stroke();
 const hx=ox+gw+26,hw=W-hx-14;if(hw>200){ctx.font='700 11px Inter,system-ui,sans-serif';ctx.fillStyle='#8B95A9';ctx.fillText('LIVE DEMO  \\u00B7  SAME NOISE, TWO MODELS',hx,18);
  ctx.fillStyle='#F5C518';ctx.font='700 13px Inter,system-ui,sans-serif';ctx.fillText('\\u03B5 = '+eps.toFixed(1)+' / 255',hx+hw-84,18);
  hud(hx,30,hw,'STANDARD MODEL',2.3,eps);hud(hx,92,hw,'ADVERSARIALLY TRAINED',6.2,eps);
  ctx.font='500 11px Inter,system-ui,sans-serif';ctx.fillStyle='#8B95A9';ctx.fillText('Illustration of the idea \\u2014 real measurements are in the tabs below.',hx,166)}
 requestAnimationFrame(frame)}
requestAnimationFrame(frame);
</script>
"""

COMPARE_HTML = """
<style>
html,body{margin:0;background:transparent;font-family:Inter,system-ui,sans-serif;color:#EEF1F8}
.wrap{position:relative;width:100%;aspect-ratio:1;border-radius:18px;overflow:hidden;border:1px solid rgba(255,255,255,.14);box-shadow:0 20px 50px rgba(0,0,0,.45);user-select:none;touch-action:none;cursor:ew-resize;background:#0b0f1a}
.wrap img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;image-rendering:pixelated;pointer-events:none}
#top{clip-path:inset(0 0 0 50%)}
.h{position:absolute;top:0;bottom:0;left:50%;width:2px;background:#fff;box-shadow:0 0 14px rgba(255,255,255,.9);pointer-events:none}
.k{position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);width:40px;height:40px;border-radius:50%;background:rgba(10,14,24,.9);border:2px solid #fff;display:grid;place-items:center;font-size:13px;font-weight:700;pointer-events:none}
.tag{position:absolute;top:10px;padding:4px 10px;border-radius:99px;font-size:11px;font-weight:700;background:rgba(0,0,0,.6)}
.l{left:10px;color:#34D399}.r{right:10px;color:#FF4D6D}
.row{display:flex;gap:8px;margin-top:10px}
button{flex:1;padding:8px 10px;border-radius:10px;border:1px solid rgba(255,255,255,.14);background:rgba(255,255,255,.05);color:#D5DBE8;font:600 12px Inter,system-ui,sans-serif;cursor:pointer;transition:all .2s}
button.on{background:linear-gradient(135deg,#FF4D6D,#C026D3);color:#fff;border-color:transparent}
.hint{margin-top:8px;font-size:11px;color:#8B95A9;text-align:center}
</style>
<div class="wrap" id="w"><img id="base" src="data:image/png;base64,__ORIG__"><img id="top" src="data:image/png;base64,__ADV__">
<div class="h" id="h"></div><div class="k">&#8596;</div><div class="tag l">ORIGINAL</div><div class="tag r" id="rt">ADVERSARIAL &#949;=__EPS__</div></div>
<div class="row"><button class="on" id="b1">Adversarial</button><button id="b2">Noise (amplified)</button></div>
<div class="hint">Drag the slider &middot; can you see any difference?</div>
<script>
const w=document.getElementById('w'),top_=document.getElementById('top'),h=document.getElementById('h'),b1=document.getElementById('b1'),b2=document.getElementById('b2'),rt=document.getElementById('rt');
const ADV='data:image/png;base64,__ADV__',NOI='data:image/png;base64,__NOISE__';let auto=true,t=0;
function set(p){p=Math.max(0,Math.min(100,p));top_.style.clipPath='inset(0 0 0 '+p+'%)';h.style.left=p+'%';w.querySelector('.k').style.left=p+'%'}
function mv(e){const r=w.getBoundingClientRect();set((e.clientX-r.left)/r.width*100)}
w.addEventListener('pointerdown',e=>{auto=false;w.setPointerCapture(e.pointerId);mv(e);w.onpointermove=mv});
w.addEventListener('pointerup',()=>{w.onpointermove=null});
setInterval(()=>{if(auto){t+=.025;set(50+42*Math.sin(t))}},30);
function show(n){top_.src=n?NOI:ADV;b1.className=n?'':'on';b2.className=n?'on':'';rt.textContent=n?'NOISE x__AMP__':'ADVERSARIAL \\u03B5=__EPS__'}
b1.onclick=()=>show(0);b2.onclick=()=>show(1);
</script>
"""


def embed(html_str: str, height: int) -> None:
    """Render a self-contained HTML/JS widget (st.iframe on new Streamlit, components.html on older)."""
    if hasattr(st, "iframe"):
        st.iframe(html_str, height=height)
    else:
        import streamlit.components.v1 as components
        components.html(html_str, height=height)


def h(s: str) -> str:
    return " ".join(line.strip() for line in s.splitlines() if line.strip())


def md(s: str) -> None:
    st.markdown(h(s), unsafe_allow_html=True)


def count_up(value: float, decimals: int = 0, suffix: str = "") -> str:
    d = max(0, min(1, decimals))
    ip, fp = divmod(int(round(float(value) * 10 ** d)), 10 ** d)
    label = f"{float(value):.{d}f}{suffix}"
    return (f'<span class="cu cu{d}" role="text" aria-label="{html.escape(label)}" '
            f'style="--ta:{ip};--tb:{fp};--suf:\'{html.escape(suffix)}\'"></span>')


def marquee(items: list[tuple[str, str]]) -> str:
    row = "".join(f'<span class="it"><i style="color:{c}"></i>{html.escape(t)}</span>' for t, c in items)
    return f'<div class="marq"><div class="tr">{row}{row}</div></div>'


def style_fig(fig: go.Figure, height: int = 360, legend: bool = True) -> go.Figure:
    fig.update_layout(template="plotly_dark", height=height, showlegend=legend,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Inter, system-ui, sans-serif", color=INK, size=13),
                      margin=dict(l=10, r=10, t=48, b=10), hoverlabel=dict(bgcolor="#121A2B", font_size=13),
                      legend=dict(orientation="h", y=1.14, x=0), transition=dict(duration=500, easing="cubic-in-out"))
    fig.update_xaxes(gridcolor="rgba(255,255,255,.06)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(255,255,255,.06)", zeroline=False)
    return fig


def show_fig(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=key)


def to_u8(a: np.ndarray) -> np.ndarray:
    """(3,H,W) float in [0,1] -> (H,W,3) uint8."""
    return (np.clip(a, 0, 1).transpose(1, 2, 0) * 255).round().astype(np.uint8)


def b64png(a_u8: np.ndarray, scale: int = 4) -> str:
    im = Image.fromarray(a_u8).resize((a_u8.shape[1] * scale, a_u8.shape[0] * scale), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


_STOPS = np.array([0, .25, .5, .75, 1.0])
_RGB = np.array([[0, 0, 4], [80, 18, 123], [182, 54, 121], [251, 136, 97], [252, 253, 191]], dtype=np.float32)


def colorize(s: np.ndarray) -> np.ndarray:
    """(H,W) in [0,1] -> (H,W,3) uint8 in a magma-like palette."""
    s = np.clip(s, 0, 1) ** 0.5
    return np.stack([np.interp(s, _STOPS, _RGB[:, c]) for c in range(3)], -1).astype(np.uint8)


# ──────────────────────────────────────────────────────────────────────────────
# Boot
# ──────────────────────────────────────────────────────────────────────────────
missing = core.artifacts_missing()
if missing:
    st.error("Some files from the Kaggle notebook are missing in the `artifacts/` folder.")
    st.markdown("Unzip **adversarial_lab_artifacts.zip** (downloaded from your Kaggle notebook output) into "
                "`artifacts/` and restart the app. Missing files:")
    st.code("\n".join(missing))
    st.stop()


@st.cache_resource(show_spinner="Loading both models…")
def get_models():
    return {n: core.load_model(n) for n in ("standard", "robust")}


@st.cache_data(show_spinner=False)
def read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(core.ART / name)


@st.cache_data(show_spinner=False)
def read_json(name: str) -> dict:
    return json.loads((core.ART / name).read_text())


@st.cache_data(show_spinner=False)
def read_samples():
    z = np.load(core.ART / "samples.npz")
    return z["images"], z["labels"]


MODELS = get_models()
CFG, RES = read_json("config.json"), read_json("results.json")
CURVES, TRADE, TRANSFER, FLIP = read_csv("robustness_curves.csv"), read_csv("tradeoff.csv"), read_csv("transfer.csv"), read_csv("flip_eps.csv")
H_STD, H_ADV = read_csv("history_standard.csv"), read_csv("history_robust.csv")
SX, SY = read_samples()
CLASSES = CFG["classes"]
EPS_TRAIN = CFG["eps_train_255"]

tr = {r["model"]: r for r in RES["tradeoff"]}
rad = RES["robustness_radius"]
clean_s, clean_r = RES["clean_test_acc"]["standard"], RES["clean_test_acc"]["robust"]
p4_s, p4_r = tr["standard"]["PGD-10 @ 4/255"] * 100, tr["robust"]["PGD-10 @ 4/255"] * 100
med_s, med_r = rad["standard"]["median_eps"], rad["robust"]["median_eps"]
TV = TRANSFER.iloc[:, 1].tolist()  # std→std, std→robust, robust→robust, robust→std


@st.cache_data(show_spinner=False)
def eps_sweep(img_bytes: bytes, shape: tuple, y: int, _models) -> pd.DataFrame:
    img01 = np.frombuffer(img_bytes, dtype=np.uint8).reshape(shape).astype(np.float32) / 255
    rows = []
    for name, m in _models.items():
        for e in SWEEP:
            xa = core.attack_np(m, img01, y, "PGD", float(e), 10) if e > 0 else img01
            p = core.predict_np(m, xa)
            rows.append({"model": name, "eps": e, "p_true": float(p[y]), "pred": CLASSES[int(p.argmax())], "flipped": int(p.argmax()) != y})
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────────
st.session_state.setdefault("eps", 4.0)
st.session_state.setdefault("pick", 0)


def set_eps(v: float) -> None:
    st.session_state["eps"] = v


def random_pick() -> None:
    st.session_state["pick"] = int(np.random.randint(len(SY)))


with st.sidebar:
    md("""<div style="display:flex;align-items:center;gap:10px;margin:2px 0 14px">
        <div style="font-size:30px">🛡️</div>
        <div><div style="font-weight:800;font-size:1.15rem;line-height:1.1;font-family:Fraunces,Georgia,serif">Attack & Defense Lab</div>
        <div class="muted">adversarial robustness</div></div></div>""")
    st.markdown("#### ⚡ Noise presets")
    pc = st.columns(3)
    pc[0].button("Gentle", on_click=set_eps, args=(2.0,), width="stretch", help="ε = 2/255")
    pc[1].button("Typical", on_click=set_eps, args=(4.0,), width="stretch", help="ε = 4/255 (training budget)")
    pc[2].button("Strong", on_click=set_eps, args=(8.0,), width="stretch", help="ε = 8/255")
    st.button("🎲 Random sample image", on_click=random_pick, width="stretch")
    st.markdown("#### How to use")
    st.markdown("1. Open **Attack Lab**\n2. Drag the before/after slider\n3. Compare both models\n4. Explore the deep-dive tabs")
    st.markdown("#### Status")
    md(f"""<span class="chip g">2 models loaded · CPU</span><span class="chip b">{len(SY)} demo images</span>
        <span class="chip">ε unit = 1/255 of pixel range</span>""")
    st.markdown("---")
    st.caption("Dataset: [Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification)")
    st.caption("Built with PyTorch · Streamlit · Plotly")

# ──────────────────────────────────────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────────────────────────────────────
md("""<div class="hero"><div class="scan"></div>
    <div class="eyebrow">AI security · Adversarial robustness · Explainable failures</div>
    <h1 class="glitch" data-t="Adversarial Attack &amp; Defense Lab">Adversarial Attack &amp; Defense Lab</h1>
    <p>Add noise you can't see, watch an image classifier change its mind — then train it to resist.
    Live FGSM and PGD attacks against a standard model and an adversarially trained one.</p></div>""")
embed(STRIP_HTML, 196)
md(f"""<div class="kpis">
    <div class="kpi bad"><div class="v">{count_up(p4_s, 1, '%')}</div><div class="l">Standard model under attack</div><div class="s">PGD-10 · ε = 4/255 · invisible noise</div></div>
    <div class="kpi good"><div class="v">{count_up(p4_r, 1, '%')}</div><div class="l">Adversarially trained model</div><div class="s">same attack, same noise</div></div>
    <div class="kpi"><div class="v">{count_up(med_r / max(med_s, 1e-9), 1, '×')}</div><div class="l">Harder to fool</div><div class="s">median fooling noise {med_s:g} → {med_r:g} /255</div></div>
    <div class="kpi"><div class="v">{count_up((clean_s - clean_r) * 100, 1, ' pts')}</div><div class="l">Price paid in clean accuracy</div><div class="s">{clean_s:.1%} → {clean_r:.1%}</div></div>
    </div>""")

feed = []
for e in (1, 2, 3, 4, 6, 8):
    s_ = CURVES[(CURVES.model == "standard") & (CURVES.eps == e)]["PGD-10"].item()
    r_ = CURVES[(CURVES.model == "robust") & (CURVES.eps == e)]["PGD-10"].item()
    feed.append((f"PGD-10 · ε={e}/255 · standard {s_:.1%} → robust {r_:.1%}", ATK if s_ < .5 else DEF))
feed += [(f"median fooling noise · standard {med_s:g}/255 · robust {med_r:g}/255", BLUE),
         (f"clean accuracy · standard {clean_s:.1%} · robust {clean_r:.1%}", GOLD),
         (f"transfer attack on robust model · accuracy {TV[1]:.1%}", VIO)]
md(marquee(feed))

tabs = st.tabs(["🎯 Attack Lab", "📉 Robustness Curves", "🔬 Fooling Radius", "🔁 Transferability", "🧠 How it works"])


def prob_html(p: np.ndarray, color: str) -> str:
    rows = "".join(
        f'<div class="pr"><span>{html.escape(CLASSES[i])}</span><div class="meter"><i style="width:{p[i] * 100:.1f}%;'
        f'background:{color if k == 0 else "#4A5670"}"></i></div><b>{p[i]:.0%}</b></div>'
        for k, i in enumerate(np.argsort(-p)))
    return f'<div>{rows}</div>'


def model_panel(name: str, p0: np.ndarray, p1: np.ndarray) -> str:
    a0, a1 = int(p0.argmax()), int(p1.argmax())
    fooled = a0 != a1
    ban = (f'<div class="banner bad">💥 Fooled: {CLASSES[a0]} → {CLASSES[a1]} ({p1[a1]:.0%} sure)</div>' if fooled
           else f'<div class="banner good">🛡️ Held: still {CLASSES[a0]} ({p1[a1]:.0%} sure)</div>')
    return h(f"""<div class="panel"><h4>{name.title()} model</h4>{ban}
        <div class="muted" style="margin-bottom:6px">Clean: {CLASSES[a0]} · {p0[a0]:.0%}</div>
        {prob_html(p1, ATK if fooled else DEF)}</div>""")


# ══════════════════════════════════════════════════════════════════════════════
# 1 · ATTACK LAB
# ══════════════════════════════════════════════════════════════════════════════
with tabs[0]:
    left, right = st.columns([1, 2.1], gap="large")
    img, true = None, None
    with left:
        st.markdown("### Mission control")
        src = st.radio("Image", ["Dataset sample", "Upload your own"], horizontal=True)
        if src == "Dataset sample":
            names = [f"#{i + 1} · {CLASSES[int(l)]}" for i, l in enumerate(SY)]
            pick = st.selectbox("Sample image", range(len(names)), format_func=lambda i: names[i], key="pick")
            img, true = SX[pick], int(SY[pick])
        else:
            up = st.file_uploader("Photo of a building, forest, glacier, mountain, sea or street", type=["png", "jpg", "jpeg", "webp"])
            if up is not None:
                img = core.pil_to_array(Image.open(up), CFG["img_size"])
            else:
                st.info("Upload a scene photo, or switch back to a dataset sample.")
        src_name = st.radio("Craft the attack on", ["standard", "robust"], horizontal=True, format_func=str.title,
                            help="The attack is optimised against this model, then tested on both.")
        kind = st.radio("Attack", ["PGD", "FGSM"], horizontal=True, help="PGD = many small steps (strong). FGSM = one big step.")
        eps = st.slider("Noise budget ε (in /255)", 0.0, 16.0, step=0.5, key="eps",
                        help="Every pixel may change by at most ε/255. Humans barely notice ε ≤ 4.")
        steps = st.slider("PGD steps", 1, 30, 10) if kind == "PGD" else 1

    if img is not None:
        x = img.astype(np.float32) / 255
        src_model = MODELS[src_name]
        y_t = true if true is not None else int(core.predict_np(src_model, x).argmax())
        y_ref = true if true is not None else int(core.predict_np(MODELS["standard"], x).argmax())
        xa = core.attack_np(src_model, x, y_t, kind, float(eps), steps) if eps > 0 else x.copy()
        delta = xa - x
        mse = float((delta ** 2).mean())
        psnr = 10 * math.log10(1 / mse) if mse > 0 else float("inf")
        amp = max(1, int(round(127 / max(eps, 0.5))))
        vis = np.clip(delta * amp + 0.5, 0, 1) if eps > 0 else np.full_like(x, 0.5)
        out = {n: (core.predict_np(m, x), core.predict_np(m, xa)) for n, m in MODELS.items()}
        maxpx = float(np.abs(delta).max()) * 255

        with right:
            ca, cb = st.columns([1.3, 1], gap="medium")
            with ca:
                embed(COMPARE_HTML.replace("__ORIG__", b64png(to_u8(x))).replace("__ADV__", b64png(to_u8(xa)))
                                .replace("__NOISE__", b64png(to_u8(vis))).replace("__EPS__", f"{eps:g}/255")
                                .replace("__AMP__", str(amp)), 470)
            with cb:
                st.image(to_u8(vis), caption=f"Noise only (× {amp} so you can see it)", width="stretch")
                md(f"""<span class="chip b">max pixel change {maxpx:.1f}/255 ({maxpx / 2.55:.1f}% of range)</span>
                    <span class="chip">PSNR {'∞' if psnr == float('inf') else f'{psnr:.1f} dB'}</span>
                    <span class="chip">{kind}{f' · {steps} steps' if kind == 'PGD' else ''}</span>
                    {f'<span class="chip g">true label: {CLASSES[true]}</span>' if true is not None else ''}""")
            p1, p2 = st.columns(2)
            p1.markdown(model_panel("standard", *out["standard"]), unsafe_allow_html=True)
            p2.markdown(model_panel("robust", *out["robust"]), unsafe_allow_html=True)

        st.markdown("#### 🔭 Deep dive on this image")
        d1, d2, d3 = st.tabs(["📈 Noise sweep", "👁️ What the models look at", "🔬 Smallest fooling noise"])

        with d1:
            st.caption("PGD-10 is run against each model at 9 noise budgets; the line shows how sure the model stays about the correct class.")
            if st.button("Run ε sweep (≈ 5–10 s)", type="primary", key="sweep_btn"):
                with st.spinner("Attacking both models at every noise level…"):
                    st.session_state["sweep"] = (img.tobytes(), y_ref, eps_sweep(img.tobytes(), img.shape, y_ref, MODELS))
            sw = st.session_state.get("sweep")
            if sw and sw[0] == img.tobytes() and sw[1] == y_ref:
                S = sw[2]
                fig = go.Figure()
                for n, col in [("standard", ATK), ("robust", DEF)]:
                    d = S[S.model == n]
                    fig.add_trace(go.Scatter(x=d.eps, y=d.p_true * 100, mode="lines+markers", name=n.title(),
                                             line=dict(color=col, width=3, shape="spline"), marker=dict(size=8),
                                             hovertemplate="ε=%{x}/255<br>%{y:.0f}% sure of the right class<extra>" + n + "</extra>"))
                    f = d[d.flipped]
                    if len(f):
                        fig.add_trace(go.Scatter(x=f.eps, y=f.p_true * 100, mode="markers", showlegend=False,
                                                 marker=dict(symbol="x", size=11, color=col, line=dict(width=2, color="#fff")),
                                                 hovertemplate="prediction flipped<extra></extra>"))
                fig.add_hline(y=50, line_dash="dot", line_color="rgba(255,255,255,.35)")
                fig.update_xaxes(title="noise budget ε (/255)")
                fig.update_yaxes(title=f"confidence in “{CLASSES[y_ref]}” (%)", range=[0, 102])
                fig.update_layout(title="Confidence in the correct class as noise grows (✕ = prediction flipped)")
                show_fig(style_fig(fig, 380), "sweep")
            else:
                st.info("Press the button to run the sweep for the selected image.")

        with d2:
            st.caption("Input-gradient saliency: which pixels the loss is most sensitive to. Robust models tend to highlight the actual objects.")
            sal = {n: colorize(core.saliency_np(m, x, y_ref)) for n, m in MODELS.items()}
            s1, s2, s3 = st.columns(3)
            s1.image(to_u8(x), caption="Image", width="stretch")
            s2.image(sal["standard"], caption="Standard model", width="stretch")
            s3.image(sal["robust"], caption="Robust model", width="stretch")

        with d3:
            st.caption("Searches an ε grid with PGD-10 and reports the first ε where each model's prediction flips.")
            if st.button("Find the smallest fooling noise (PGD-10)", type="primary", key="flip_btn"):
                with st.spinner("Searching noise budgets on both models…"):
                    found = {n: core.min_flip_np(m, x, y_ref) for n, m in MODELS.items()}
                f1, f2, f3 = st.columns(3)
                fmt = lambda v: "not fooled ≤ 16/255" if v is None else ("already wrong" if v == 0 else f"{v:g}/255")
                f1.metric("Standard model flips at", fmt(found["standard"]))
                f2.metric("Robust model flips at", fmt(found["robust"]))
                a, b = found["standard"], found["robust"]
                if a is not None and (b is None or b > a):
                    f3.metric("Robust is harder to fool by", "≥ " + (f"{16 / max(a, 0.5):.0f}×" if b is None else f"{b / max(a, 0.5):.1f}×"))
                else:
                    f3.metric("Robust is harder to fool by", "no gain on this image")

# ══════════════════════════════════════════════════════════════════════════════
# 2 · ROBUSTNESS CURVES
# ══════════════════════════════════════════════════════════════════════════════
with tabs[1]:
    st.markdown("### Scorecard (full 3,000-image test set)")

    def gauge(v: float, title: str, color: str) -> go.Figure:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=v, number={"suffix": "%", "valueformat": ".1f", "font": {"size": 40, "color": "#fff"}},
            title={"text": title, "font": {"size": 13, "color": MUTED}},
            gauge={"axis": {"range": [0, 100], "tickcolor": MUTED, "tickfont": {"size": 10}}, "bar": {"color": color, "thickness": .3},
                   "bgcolor": "rgba(0,0,0,0)", "borderwidth": 0,
                   "steps": [{"range": [0, 33], "color": "rgba(255,77,109,.18)"}, {"range": [33, 66], "color": "rgba(245,197,24,.16)"},
                             {"range": [66, 100], "color": "rgba(52,211,153,.18)"}]}))
        return style_fig(fig, 250, legend=False).update_layout(margin=dict(l=24, r=24, t=50, b=0))

    g1, g2, g3 = st.columns([1, 1, 1.5], gap="medium")
    with g1:
        show_fig(gauge(p4_s, "Standard · PGD-10, ε=4/255", ATK), "g_std")
    with g2:
        show_fig(gauge(p4_r, "Robust · PGD-10, ε=4/255", DEF), "g_rob")
    with g3:
        cats = ["Clean accuracy", "PGD ε=2", "PGD ε=4", "PGD ε=8", "Foreign attacks", "Fooling radius"]
        top_r = max(med_s, med_r)
        vs = [clean_s * 100, tr["standard"]["PGD-10 @ 2/255"] * 100, p4_s, tr["standard"]["PGD-10 @ 8/255"] * 100, TV[3] * 100, med_s / top_r * 100]
        vr = [clean_r * 100, tr["robust"]["PGD-10 @ 2/255"] * 100, p4_r, tr["robust"]["PGD-10 @ 8/255"] * 100, TV[1] * 100, med_r / top_r * 100]
        fig = go.Figure()
        for n, v, col, fc in [("Standard", vs, ATK, "rgba(255,77,109,.18)"), ("Robust", vr, DEF, "rgba(52,211,153,.18)")]:
            fig.add_trace(go.Scatterpolar(r=v + v[:1], theta=cats + cats[:1], name=n, fill="toself", fillcolor=fc,
                                          line=dict(color=col, width=3), hovertemplate="%{theta}: %{r:.1f}<extra>" + n + "</extra>"))
        fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(range=[0, 100], gridcolor="rgba(255,255,255,.12)", tickfont=dict(size=9)),
                                     angularaxis=dict(gridcolor="rgba(255,255,255,.12)")), title="Overall profile (higher = better)")
        show_fig(style_fig(fig, 300), "radar")

    st.markdown("### Accuracy vs. noise budget")
    atk = st.radio("Attack", ["PGD-10", "FGSM"], horizontal=True, key="curve_atk")
    fig = go.Figure()
    for n, col in [("standard", ATK), ("robust", DEF)]:
        d = CURVES[CURVES.model == n]
        fig.add_trace(go.Scatter(x=d.eps, y=d[atk] * 100, mode="lines+markers", name=n.title(), line=dict(color=col, width=3),
                                 marker=dict(size=9), hovertemplate="ε=%{x}/255<br>%{y:.1f}%<extra>" + n + "</extra>"))
    fig.add_vline(x=EPS_TRAIN, line_dash="dot", line_color="rgba(255,255,255,.5)", annotation_text="training ε", annotation_position="top right")
    fig.update_xaxes(title="noise budget ε (/255)")
    fig.update_yaxes(title="test accuracy (%)", range=[0, 100])
    fig.update_layout(title=f"{atk}: standard collapses, robust degrades gracefully")
    show_fig(style_fig(fig, 420), "curves")
    st.markdown("#### Trade-off table")
    TT = TRADE.rename(columns={"clean acc": "Clean accuracy"})
    st.dataframe(TT, hide_index=True, width="stretch", column_config={
        c: st.column_config.ProgressColumn(c, min_value=0.0, max_value=1.0, format="%.3f") for c in TT.columns if c != "model"})
    st.caption("The robust model pays a few points of clean accuracy and in return keeps most of its accuracy under attack. "
               "FGSM is weaker than PGD on the robust model and accuracy falls smoothly with ε — both signs the defence is real "
               "and not just hidden gradients.")

# ══════════════════════════════════════════════════════════════════════════════
# 3 · FOOLING RADIUS
# ══════════════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.markdown("### Smallest noise that flips each image")
    st.caption("For the first 500 test images, PGD-10 searched an ε grid; each bar is the share of correctly classified "
               "images first fooled at that ε.")

    def radius_counts(col: str, ok: str) -> tuple[list[float], int]:
        sel = FLIP[FLIP[ok].astype(bool)][col]
        n = len(sel)
        vc = sel.dropna().round(3).value_counts().reindex(GRID).fillna(0)
        return [100 * v / n for v in list(vc.values) + [sel.isna().sum()]], n

    labels = [f"{g:g}" for g in GRID] + ["never ≤16"]
    fig = go.Figure()
    for n, col, c, ok in [("standard", "standard", ATK, "std_ok"), ("robust", "robust", DEF, "adv_ok")]:
        vals, cnt = radius_counts(col, ok)
        fig.add_trace(go.Bar(x=labels, y=vals, name=f"{n.title()} (n={cnt})", marker_color=c,
                             hovertemplate="%{x}/255<br>%{y:.1f}% of images<extra>" + n + "</extra>"))
    fig.update_layout(barmode="group", title="Where do images first flip?")
    fig.update_xaxes(title="first ε that fools the model (/255)")
    fig.update_yaxes(title="% of images")
    show_fig(style_fig(fig, 400), "radius")
    k1, k2, k3 = st.columns(3)
    k1.metric("Median fooling noise — standard", f"{med_s:g}/255")
    k2.metric("Median fooling noise — robust", f"{med_r:g}/255", f"{med_r / max(med_s, 1e-9):.1f}× larger")
    k3.metric("Never fooled up to 16/255 (robust)", f"{rad['robust']['never_flipped_pct']:.1f}%")
    st.caption("The standard model is fooled by noise most people cannot see (≈2/255). The robust model needs several times more.")

# ══════════════════════════════════════════════════════════════════════════════
# 4 · TRANSFERABILITY
# ══════════════════════════════════════════════════════════════════════════════
with tabs[3]:
    st.markdown("### Do attacks carry over from one model to the other?")
    z = [[TV[0], TV[1]], [TV[3], TV[2]]]
    fig = go.Figure(go.Heatmap(z=z, x=["evaluated on standard", "evaluated on robust"], y=["crafted on standard", "crafted on robust"],
                               text=[[f"{v:.1%}" for v in r] for r in z], texttemplate="%{text}", textfont=dict(size=20, color="#fff"),
                               colorscale=[[0, "#B91C3C"], [.5, "#B7791F"], [1, "#047857"]], zmin=0, zmax=1, showscale=False,
                               xgap=6, ygap=6, hovertemplate="%{y} → %{x}<br>accuracy %{z:.1%}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title="Accuracy under PGD-10, ε = 4/255 (1,000 test images) — red = the attack worked")
    show_fig(style_fig(fig, 360, legend=False), "transfer")
    md("""<div class="card"><h4>What this shows</h4><ul>
        <li><b>Diagonal = white-box</b> (attacker sees the model): devastating on the standard model, much weaker on the robust one.</li>
        <li><b>Off-diagonal = transfer</b> (noise crafted on the other model): far less effective — noise tailored to a brittle model barely fools the robust one.</li>
        <li>Robust models learn smoother, more object-like features, so brittle-model noise does not carry over.</li></ul></div>""")

# ══════════════════════════════════════════════════════════════════════════════
# 5 · HOW IT WORKS
# ══════════════════════════════════════════════════════════════════════════════
with tabs[4]:
    md("""<div class="flow">
        <div class="step"><b>1 · Train</b><span>ResNet-18 learns to classify 6 scene types</span></div>
        <div class="step"><b>2 · Attack</b><span>Gradients tell us which tiny pixel changes hurt most</span></div>
        <div class="step"><b>3 · Fool</b><span>Invisible noise flips the label with high confidence</span></div>
        <div class="step"><b>4 · Defend</b><span>Retrain on worst-case noisy copies of every batch</span></div>
        <div class="step"><b>5 · Verify</b><span>Re-attack with PGD, check transfer and fooling radius</span></div></div>""")
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("### The attacks")
        st.markdown("**FGSM** — one step in the direction that increases the loss:")
        st.latex(r"x_{adv}=\mathrm{clip}\big(x+\varepsilon\cdot\mathrm{sign}(\nabla_x L(f(x),y))\big)")
        st.markdown("**PGD** — many small steps, projected back into the ε-ball around x:")
        st.latex(r"x_{t+1}=\Pi_{B_\infty(x,\varepsilon)}\big(x_t+\alpha\cdot\mathrm{sign}(\nabla_x L(f(x_t),y))\big)")
        st.markdown("### The defence")
        st.markdown("**Adversarial training** — learn from the worst-case example of every batch (clean + PGD-3, ε = 4/255):")
        st.latex(r"\min_\theta\ \mathbb{E}\big[L(f_\theta(x),y)+L(f_\theta(x+\delta^*),y)\big]")
    with b:
        st.markdown("### Training curves")
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Training loss", "Validation accuracy"), horizontal_spacing=0.12)
        fig.add_trace(go.Scatter(x=H_STD.epoch, y=H_STD.loss, name="Standard", line=dict(color=ATK, width=3)), row=1, col=1)
        fig.add_trace(go.Scatter(x=H_ADV.epoch, y=H_ADV.loss, name="Robust", line=dict(color=DEF, width=3)), row=1, col=1)
        fig.add_trace(go.Scatter(x=H_STD.epoch, y=H_STD.val_acc * 100, name="Standard clean", line=dict(color=ATK, width=3), showlegend=False), row=1, col=2)
        fig.add_trace(go.Scatter(x=H_ADV.epoch, y=H_ADV.val_acc * 100, name="Robust clean", line=dict(color=DEF, width=3), showlegend=False), row=1, col=2)
        fig.add_trace(go.Scatter(x=H_ADV.epoch, y=H_ADV.val_pgd4 * 100, name="Robust under PGD", line=dict(color=GOLD, width=3, dash="dot")), row=1, col=2)
        fig.update_xaxes(title="epoch")
        show_fig(style_fig(fig, 340), "hist")
        md("""<div class="card"><h4>Honest limitations</h4><ul>
            <li>Evaluated with PGD-10 and FGSM; stronger suites (e.g. AutoAttack) would likely lower the robust numbers a little.</li>
            <li>Small model, 96×96 images and one dataset — the trends matter more than the exact figures.</li>
            <li>Adversarial training costs accuracy on clean images and about 3× the training time.</li>
            <li>The animated strip at the top is an illustration of the idea, not a measurement.</li></ul></div>""")
    st.caption("References: Goodfellow et al. 2015 (FGSM) · Madry et al. 2018 (PGD & adversarial training) · "
               "Intel Image Classification dataset by Puneet Bansal on Kaggle.")