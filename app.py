"""
Adversarial Attack & Defense Lab
================================
Add noise you can't see, watch an image classifier change its mind, then see how
adversarial training makes it resist. Live FGSM / PGD attacks on CPU.

Run:  streamlit run app.py
"""
from __future__ import annotations

import html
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

import torch  # noqa: E402
from lab import core  # noqa: E402

ATK, DEF, BLUE, GOLD, VIO, INK, MUTED = "#FF4D6D", "#34D399", "#60A5FA", "#F5C518", "#A78BFA", "#E8ECF4", "#8B95A9"
GRID = list(core.FLIP_GRID)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,700;9..144,800&family=Inter:wght@400;500;600;700&display=swap');
@property --ang{syntax:'<angle>';inherits:false;initial-value:0deg}
@property --ta{syntax:'<integer>';inherits:false;initial-value:0}
@property --tb{syntax:'<integer>';inherits:false;initial-value:0}
:root{--atk:#FF4D6D;--def:#34D399;--blue:#60A5FA;--gold:#F5C518;--ink:#EEF1F8;--mute:#8B95A9;
 --glass:rgba(255,255,255,.04);--line:rgba(255,255,255,.09);--ease:cubic-bezier(.2,.8,.2,1)}
.stApp{font-family:'Inter',system-ui,sans-serif;color:var(--ink);background:#06080F}
.stApp::before{content:"";position:fixed;inset:-25%;z-index:0;pointer-events:none;filter:blur(50px);
 background:radial-gradient(520px 420px at 12% 8%,rgba(255,77,109,.14),transparent 70%),
 radial-gradient(560px 460px at 90% 6%,rgba(96,165,250,.13),transparent 70%),
 radial-gradient(640px 520px at 50% 105%,rgba(52,211,153,.10),transparent 70%);animation:haze 26s ease-in-out infinite alternate}
.stApp::after{content:"";position:fixed;inset:0;z-index:0;pointer-events:none;opacity:.045;mix-blend-mode:overlay;
 background-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='160' height='160'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='.9' numOctaves='2'/></filter><rect width='100%' height='100%' filter='url(%23n)'/></svg>")}
@keyframes haze{to{transform:translate3d(4%,3%,0) scale(1.08)}}
header[data-testid="stHeader"]{background:transparent}
#MainMenu,footer{visibility:hidden}
.block-container{position:relative;z-index:1;padding-top:1.2rem;padding-bottom:3rem;max-width:1280px}
section[data-testid="stSidebar"]{z-index:2;background:linear-gradient(180deg,rgba(14,20,36,.92),rgba(8,11,20,.96));border-right:1px solid var(--line)}
::selection{background:rgba(255,77,109,.35)}
h1,h2,h3,h4{letter-spacing:-.015em}
div[data-testid="stElementContainer"]{animation:rise .6s var(--ease) both}
@keyframes rise{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:none}}
@keyframes pop{0%{opacity:0;transform:scale(.94)}60%{transform:scale(1.02)}100%{opacity:1;transform:none}}
@keyframes shake{20%{transform:translateX(-6px)}40%{transform:translateX(5px)}60%{transform:translateX(-3px)}80%{transform:translateX(2px)}}

.hero{position:relative;overflow:hidden;padding:40px 36px 36px;border-radius:26px;margin-bottom:16px;isolation:isolate;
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
.hero p{position:relative;z-index:3;margin:0;color:#B9C2D6;font-size:1.04rem;max-width:720px;line-height:1.6}
.hero:after{content:"🛡️";position:absolute;right:30px;top:18px;font-size:112px;opacity:.07;z-index:1;animation:bob 7s ease-in-out infinite}
@keyframes bob{50%{transform:translateY(-8px) rotate(-6deg)}}

.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin:0 0 18px}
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

.banner{padding:12px 16px;border-radius:14px;font-weight:700;margin-bottom:10px;animation:pop .5s var(--ease) both}
.banner.bad{background:rgba(255,77,109,.12);border:1px solid rgba(255,77,109,.5);color:var(--atk);animation:pop .5s var(--ease) both,shake .5s .1s}
.banner.good{background:rgba(52,211,153,.12);border:1px solid rgba(52,211,153,.5);color:var(--def)}
.panel{padding:16px 18px;border-radius:18px;background:var(--glass);border:1px solid var(--line)}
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

div[data-baseweb="tab-list"]{gap:4px;padding:6px;border-radius:16px;background:var(--glass);border:1px solid var(--line);overflow-x:auto}
div[data-baseweb="tab-border"],div[data-baseweb="tab-highlight"]{display:none}
button[data-baseweb="tab"]{border-radius:11px;padding:9px 15px;font-weight:600;color:var(--mute);transition:all .25s var(--ease)}
button[data-baseweb="tab"]:hover{color:#fff;background:rgba(255,255,255,.06)}
button[data-baseweb="tab"][aria-selected="true"]{color:#fff;background:linear-gradient(135deg,#FF4D6D,#C026D3);box-shadow:0 6px 20px rgba(255,77,109,.3)}
div[data-baseweb="tab-panel"]{animation:rise .5s var(--ease) both}
.stButton>button{position:relative;overflow:hidden;border-radius:12px;font-weight:600;border:1px solid var(--line);background:var(--glass);transition:transform .25s var(--ease),border-color .25s,box-shadow .25s}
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

# ──────────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    md("""<div style="display:flex;align-items:center;gap:10px;margin:2px 0 14px">
        <div style="font-size:30px">🛡️</div>
        <div><div style="font-weight:800;font-size:1.15rem;line-height:1.1;font-family:Fraunces,Georgia,serif">Attack & Defense Lab</div>
        <div class="muted">adversarial robustness</div></div></div>""")
    st.markdown("#### How to use")
    st.markdown("1. Open **Attack Lab**\n2. Pick an image and a noise budget ε\n3. Watch both models react\n4. Hit **find the smallest fooling noise**")
    st.markdown("#### Status")
    md(f"""<span class="chip g">2 models loaded · CPU</span><span class="chip b">{len(SY)} demo images</span>
        <span class="chip">ε unit = 1/255 of pixel range</span>""")
    st.markdown("---")
    st.caption("Dataset: [Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification)")
    st.caption("Built with PyTorch · Streamlit · Plotly")

# ──────────────────────────────────────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────────────────────────────────────
md(f"""<div class="hero"><div class="scan"></div>
    <div class="eyebrow">AI security · Adversarial robustness · Explainable failures</div>
    <h1>Adversarial Attack &amp; Defense Lab</h1>
    <p>Add noise you can't see, watch an image classifier change its mind — then train it to resist.
    Live FGSM and PGD attacks against a standard model and an adversarially trained one.</p></div>
    <div class="kpis">
    <div class="kpi bad"><div class="v">{count_up(p4_s, 1, '%')}</div><div class="l">Standard model under attack</div><div class="s">PGD-10 · ε = 4/255 · invisible noise</div></div>
    <div class="kpi good"><div class="v">{count_up(p4_r, 1, '%')}</div><div class="l">Adversarially trained model</div><div class="s">same attack, same noise</div></div>
    <div class="kpi"><div class="v">{count_up(med_r / max(med_s, 1e-9), 1, '×')}</div><div class="l">Harder to fool</div><div class="s">median fooling noise {med_s:g} → {med_r:g} /255</div></div>
    <div class="kpi"><div class="v">{count_up((clean_s - clean_r) * 100, 1, ' pts')}</div><div class="l">Price paid in clean accuracy</div><div class="s">{clean_s:.1%} → {clean_r:.1%}</div></div>
    </div>""")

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
    left, right = st.columns([1, 1.7], gap="large")
    img, true = None, None
    with left:
        st.markdown("### Set up the attack")
        src = st.radio("Image", ["Dataset sample", "Upload your own"], horizontal=True)
        if src == "Dataset sample":
            names = [f"#{i + 1} · {CLASSES[int(l)]}" for i, l in enumerate(SY)]
            pick = st.selectbox("Sample image", range(len(names)), format_func=lambda i: names[i])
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
        eps = st.slider("Noise budget ε (in /255)", 0.0, 16.0, 4.0, 0.5,
                        help="Every pixel may change by at most ε/255. Humans barely notice ε ≤ 4.")
        steps = st.slider("PGD steps", 1, 30, 10) if kind == "PGD" else 1

    if img is not None:
        x = torch.from_numpy(img).float().div(255).unsqueeze(0)
        src_model = MODELS[src_name]
        y_t = true if true is not None else int(core.predict(src_model, x).argmax())
        xa = core.attack(src_model, x, y_t, kind, eps / 255, steps)
        delta = xa - x
        mse = float((delta ** 2).mean())
        psnr = 10 * math.log10(1 / mse) if mse > 0 else float("inf")
        vis = ((delta / (2 * eps / 255) + 0.5).clamp(0, 1) if eps > 0 else torch.full_like(x, 0.5))
        out = {n: (core.predict(m, x)[0], core.predict(m, xa)[0]) for n, m in MODELS.items()}

        def to_img(t: torch.Tensor) -> np.ndarray:
            return (t[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)

        with right:
            c1, c2, c3 = st.columns(3)
            c1.image(to_img(x), caption="Original", width="stretch")
            c2.image(to_img(xa), caption=f"Adversarial ({kind}, ε={eps:g}/255)", width="stretch")
            c3.image(to_img(vis), caption="Noise (amplified)", width="stretch")
            maxpx = float(delta.abs().max()) * 255
            md(f"""<span class="chip b">max pixel change {maxpx:.1f}/255 ({maxpx / 2.55:.1f}% of range)</span>
                <span class="chip">PSNR {'∞' if psnr == float('inf') else f'{psnr:.1f} dB'}</span>
                {f'<span class="chip g">true label: {CLASSES[true]}</span>' if true is not None else ''}""")
            p1, p2 = st.columns(2)
            p1.markdown(model_panel("standard", *out["standard"]), unsafe_allow_html=True)
            p2.markdown(model_panel("robust", *out["robust"]), unsafe_allow_html=True)

        st.markdown("#### 🔬 How small can the noise be?")
        if st.button("Find the smallest fooling noise for this image (PGD-10)", type="primary", key="flip_btn"):
            with st.spinner("Searching noise budgets on both models…"):
                found = {}
                for n, m in MODELS.items():
                    yy = true if true is not None else int(core.predict(m, x).argmax())
                    found[n] = core.min_flip(m, x, yy)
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
    st.markdown("### Accuracy vs. noise budget (full 3,000-image test set)")
    atk = st.radio("Attack", ["PGD-10", "FGSM"], horizontal=True, key="curve_atk")
    fig = go.Figure()
    for n, col in [("standard", ATK), ("robust", DEF)]:
        d = CURVES[CURVES.model == n]
        fig.add_trace(go.Scatter(x=d.eps, y=d[atk] * 100, mode="lines+markers", name=n.title(), line=dict(color=col, width=3),
                                 marker=dict(size=9),
                                 hovertemplate="ε=%{x}/255<br>%{y:.1f}%<extra>" + n + "</extra>"))
    fig.add_vline(x=EPS_TRAIN, line_dash="dot", line_color="rgba(255,255,255,.5)",
                  annotation_text="training ε", annotation_position="top right")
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
    T = TRANSFER.copy()
    T.columns = ["pair", "accuracy"]
    fig = go.Figure(go.Bar(x=T["accuracy"] * 100, y=T["pair"], orientation="h",
                           marker_color=[ATK, GOLD, DEF, GOLD],
                           text=[f"{v:.1%}" for v in T["accuracy"]], textposition="outside", cliponaxis=False))
    fig.update_xaxes(range=[0, 105], title="accuracy under attack (%) — lower means the attack worked")
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title="PGD-10, ε = 4/255, first 1,000 test images")
    show_fig(style_fig(fig, 340, legend=False), "transfer")
    md("""<div class="card"><h4>What this shows</h4><ul>
        <li><b>White-box</b> (attacker sees the model) is devastating against the standard model and much weaker against the robust one.</li>
        <li><b>Transfer</b> (attack crafted on the other model) is far less effective — the standard model's noise barely fools the robust model.</li>
        <li>Robust models learn smoother, more object-like features, so noise tailored to a brittle model does not carry over.</li></ul></div>""")

# ══════════════════════════════════════════════════════════════════════════════
# 5 · HOW IT WORKS
# ══════════════════════════════════════════════════════════════════════════════
with tabs[4]:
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
            <li>Adversarial training costs accuracy on clean images and about 3× the training time.</li></ul></div>""")
    st.caption("References: Goodfellow et al. 2015 (FGSM) · Madry et al. 2018 (PGD & adversarial training) · "
               "Intel Image Classification dataset by Puneet Bansal on Kaggle.")
