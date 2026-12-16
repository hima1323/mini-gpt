"""Streamlit demo: write Shakespeare with mini-gpt and look inside its attention.

streamlit run app/streamlit_app.py
MINIGPT_CKPT=runs/shakespeare-char/ckpt.pt streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import torch  # noqa: E402

from minigpt.sample import generate_text  # noqa: E402
from minigpt.tokenizer import CharTokenizer, load_tokenizer  # noqa: E402
from minigpt.utils import load_checkpoint, pick_device  # noqa: E402
from minigpt.viz import attention_maps  # noqa: E402

DEFAULT_CKPT = ROOT / "checkpoints" / "shakespeare-char-cpu.pt"
CKPT = Path(os.environ.get("MINIGPT_CKPT", DEFAULT_CKPT))
RUN_LOG = ROOT / "assets" / "cpu_run_log.jsonl"

PROMPTS = {
    "Romeo": "ROMEO:\n",
    "Juliet": "JULIET:\nO ",
    "Citizen": "First Citizen:\nWe are accounted poor citizens",
    "Richard": "KING RICHARD III:\nNow is the ",
    "Blank": "\n",
}

INK = "#1c1b19"
MUTED = "#6b665e"
PAPER = "#faf8f4"
RULE = "#e4dfd6"
ACCENT = "#8a2b2b"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=EB+Garamond:ital,wght@0,400;0,500;1,400&family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, label, input, textarea, button {{
  font-family: 'Inter', system-ui, sans-serif;
}}
.block-container {{max-width: 1120px; padding-top: 2.2rem; padding-bottom: 3rem;}}
h1, h2, h3 {{font-family: 'EB Garamond', Georgia, serif !important; font-weight: 500 !important; color: {INK};}}
.mg-kicker {{text-transform: uppercase; letter-spacing: .12em; font-size: .72rem; color: {ACCENT}; font-weight: 600;}}
.mg-title {{font-family: 'EB Garamond', Georgia, serif; font-size: 2.6rem; line-height: 1.05; margin: .15rem 0 .4rem; color: {INK};}}
.mg-lede {{color: {MUTED}; font-size: 1.02rem; max-width: 46rem; margin-bottom: 1.1rem;}}
.mg-stats {{display: flex; flex-wrap: wrap; gap: 0; border-top: 1px solid {RULE}; border-bottom: 1px solid {RULE};
  margin: .4rem 0 1.4rem;}}
.mg-stat {{padding: .7rem 1.4rem .7rem 0; margin-right: 1.4rem; border-right: 1px solid {RULE};}}
.mg-stat:last-child {{border-right: none;}}
.mg-stat b {{display: block; font-size: 1.15rem; font-weight: 600; color: {INK}; font-variant-numeric: tabular-nums;}}
.mg-stat span {{font-size: .74rem; color: {MUTED}; text-transform: uppercase; letter-spacing: .06em;}}
.mg-page {{background: {PAPER}; border: 1px solid {RULE}; border-radius: 6px; padding: 1.4rem 1.7rem;
  font-family: 'EB Garamond', Georgia, serif; font-size: 1.14rem; line-height: 1.6; color: {INK};
  white-space: pre-wrap; min-height: 420px; max-height: 620px; overflow-y: auto;}}
.mg-page .prompt {{color: {ACCENT};}}
.mg-page.empty {{color: {MUTED}; font-style: italic; display: flex; align-items: center; justify-content: center;}}
.mg-meta {{color: {MUTED}; font-size: .82rem; font-variant-numeric: tabular-nums; margin-top: .45rem;}}
.mg-note {{color: {MUTED}; font-size: .9rem;}}
dl.mg-spec {{display: grid; grid-template-columns: max-content 1fr; gap: .45rem 1.2rem; margin: .2rem 0 1rem;
  padding: .9rem 0; border-top: 1px solid {RULE}; border-bottom: 1px solid {RULE};}}
dl.mg-spec dt {{color: {MUTED}; font-size: .86rem;}}
dl.mg-spec dd {{margin: 0; color: {INK}; font-variant-numeric: tabular-nums;}}
div[data-testid="stSegmentedControl"] {{margin-bottom: .6rem;}}
footer {{visibility: hidden;}}
@media (max-width: 640px) {{
  .mg-title {{font-size: 2rem;}}
  .mg-stat {{padding-right: .9rem; margin-right: .9rem;}}
  .mg-page {{padding: 1rem 1.1rem; font-size: 1.05rem;}}
}}
</style>
"""


@st.cache_resource(show_spinner="Loading the model…")
def load(path: str):  # type: ignore[no-untyped-def]
    torch.set_grad_enabled(False)
    device = pick_device()
    model, ckpt = load_checkpoint(path, device)
    model.eval()
    tok_meta = ckpt.get("tokenizer")
    if tok_meta is not None:  # bundled checkpoints carry their own vocabulary
        tok = CharTokenizer(tok_meta["chars"])
    else:
        tok = load_tokenizer(ROOT / ckpt["config"]["train"]["data_dir"] / "tokenizer.json")
    return model, tok, ckpt


def escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def header(model, ckpt) -> None:  # type: ignore[no-untyped-def]
    c = model.cfg
    val = ckpt.get("best_val_loss")
    stats = [
        (f"{model.num_params() / 1e6:.2f}M", "parameters"),
        (f"{c.n_layer} × {c.n_head}", "layers × heads"),
        (f"{c.block_size}", "characters of context"),
        (f"{val:.3f}" if isinstance(val, float) else "n/a", "validation loss"),
        (str(next(model.parameters()).device).upper(), "running on"),
    ]
    cells = "".join(f"<div class='mg-stat'><b>{v}</b><span>{k}</span></div>" for v, k in stats)
    st.markdown(
        "<div class='mg-kicker'>A transformer, written from scratch</div>"
        "<div class='mg-title'>mini-gpt</div>"
        "<div class='mg-lede'>A small GPT that learned to write by reading the complete works "
        "of Shakespeare one character at a time. No pretrained weights, no libraries beyond PyTorch.</div>"
        f"<div class='mg-stats'>{cells}</div>",
        unsafe_allow_html=True,
    )


def _use_preset() -> None:
    choice = st.session_state.get("preset")
    if choice:
        st.session_state["prompt"] = PROMPTS[choice]


def view_write(model, tok) -> None:  # type: ignore[no-untyped-def]
    st.session_state.setdefault("prompt", PROMPTS["Romeo"])
    left, right = st.columns([2, 3], gap="large")
    with left:
        st.pills("Start from", list(PROMPTS), default="Romeo", key="preset", on_change=_use_preset)
        with st.form("write", border=False):
            prompt = st.text_area(
                "Opening lines",
                key="prompt",
                height=100,
                help="Speeches start with a name in capitals and a colon.",
            )
            length = st.slider("Length (characters)", 100, 1500, 500, 50)
            temperature = st.slider(
                "Temperature",
                0.0,
                1.5,
                0.8,
                0.05,
                help="Lower is safer and more repetitive. 0 always picks the likeliest character.",
            )
            with st.expander("Sampling details"):
                top_k = st.slider(
                    "Top-k", 0, tok.vocab_size, 40, help="Keep only the k likeliest characters. 0 keeps all."
                )
                top_p = st.slider(
                    "Top-p (nucleus)",
                    0.1,
                    1.0,
                    1.0,
                    0.05,
                    help="Keep the smallest set of characters whose probability adds up to p. 1.0 keeps all.",
                )
                seed = st.number_input("Seed", value=-1, step=1, help="Use -1 for a new sample every time.")
            submitted = st.form_submit_button("Write", type="primary", use_container_width=True)
    with right:
        if submitted:
            try:
                tok.encode(prompt)
            except ValueError as err:
                st.error(f"{err}. The model only knows the 65 characters used in Tiny Shakespeare.")
                return
            t0 = time.perf_counter()
            with st.spinner("Writing…"):
                text = generate_text(
                    model,
                    tok,
                    prompt,
                    int(length),
                    float(temperature),
                    int(top_k) or None,
                    float(top_p) if top_p < 1 else None,
                    int(seed) if seed >= 0 else None,
                )
            dt = time.perf_counter() - t0
            st.session_state["sample"] = (prompt, text[len(prompt) :], int(length), dt)
        sample = st.session_state.get("sample")
        if sample is None:
            st.markdown(
                "<div class='mg-page empty'>Choose an opening and press Write.</div>", unsafe_allow_html=True
            )
            return
        prompt, body, n, dt = sample
        st.markdown(
            f"<div class='mg-page'><span class='prompt'>{escape(prompt)}</span>{escape(body)}</div>"
            f"<div class='mg-meta'>{n:,} characters in {dt:.2f} s · {n / dt:,.0f} per second, "
            "with a key/value cache</div>",
            unsafe_allow_html=True,
        )
        st.download_button("Download as text", prompt + body, "mini-gpt-sample.txt", "text/plain")


def label(ch: str) -> str:
    return {" ": "␣", "\n": "↵"}.get(ch, ch)


def view_attention(model, tok) -> None:  # type: ignore[no-untyped-def]
    st.markdown(
        "<p class='mg-note'>Each row is a position the model is predicting from; each column is an earlier "
        "character it can look at. Darker squares get more weight. The upper triangle is empty because "
        "the model can never see ahead.</p>",
        unsafe_allow_html=True,
    )
    heads = ["All heads (average)"] + [f"Head {i}" for i in range(1, model.cfg.n_head + 1)]
    st.session_state.setdefault("att_layer", model.cfg.n_layer)
    st.session_state.setdefault("att_head", heads[0])
    st.session_state.setdefault("att_text", "ROMEO:\nBut soft, what light\nthrough yonder window")
    if model.cfg.n_layer >= 2 and model.cfg.n_head >= 4 and CKPT == DEFAULT_CKPT:
        st.button(
            "Show the line-break head (layer 2, head 4)",
            on_click=lambda: st.session_state.update(att_layer=2, att_head="Head 4"),
            help="On held-out text this head puts about 90% of its attention on line breaks.",
        )
    c1, c2, c3 = st.columns([3, 1, 2])
    text = c1.text_area("Text (the last 48 characters are shown)", key="att_text", height=80)
    layer = c2.selectbox("Layer", list(range(1, model.cfg.n_layer + 1)), key="att_layer")
    head = c3.selectbox("Head", heads, key="att_head")
    text = text[-48:] or "\n"
    try:
        maps, tokens = attention_maps(model, tok, text)
    except ValueError as err:
        st.error(f"{err}. The model only knows the characters used in Tiny Shakespeare.")
        return
    layer_maps = maps[layer - 1]
    w = layer_maps.mean(0) if head.startswith("All") else layer_maps[int(head.split()[-1]) - 1]
    n = len(tokens)
    rows = [
        {
            "q": i,
            "k": j,
            "query": f"{i:02d} {label(tokens[i])}",
            "key": f"{j:02d} {label(tokens[j])}",
            "weight": float(w[i, j]),
        }
        for i in range(n)
        for j in range(i + 1)
    ]
    df = pd.DataFrame(rows)
    order = [f"{i:02d} {label(t)}" for i, t in enumerate(tokens)]
    axis = alt.Axis(
        labelExpr="slice(datum.value, 3)",
        labelFont="Inter",
        labelFontSize=10,
        labelColor=INK,
        labelOverlap=False,
        labelPadding=3,
        ticks=False,
        domain=False,
        labelAngle=0,
    )
    size = max(300, min(600, 13 * n))
    chart = (
        alt.Chart(df)
        .mark_rect()
        .encode(
            x=alt.X("key:O", sort=order, title="looks at (key)", axis=axis),
            y=alt.Y("query:O", sort=order, title="predicting from (query)", axis=axis),
            color=alt.Color(
                "weight:Q",
                scale=alt.Scale(range=[PAPER, ACCENT], domain=[0, float(w.max())]),
                legend=alt.Legend(title="weight", format=".2f", orient="right"),
            ),
            tooltip=[
                alt.Tooltip("query:N", title="query"),
                alt.Tooltip("key:N", title="key"),
                alt.Tooltip("weight:Q", format=".3f"),
            ],
        )
        .properties(width=size, height=size)
        .configure_view(strokeWidth=0)
        .configure_axis(titleFont="Inter", titleColor=MUTED, titleFontWeight=500)
    )
    st.altair_chart(chart, use_container_width=False)
    top = df[df.q == n - 1].nlargest(5, "weight")
    st.caption(
        "From the last character, this head looks most at: "
        + ", ".join(f"{label(tokens[int(r.k)])!s} ({r.weight:.0%})" for r in top.itertuples())
    )


def view_model(model, ckpt) -> None:  # type: ignore[no-untyped-def]
    c = model.cfg
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Training curve")
        if RUN_LOG.exists():
            rows = [json.loads(x) for x in RUN_LOG.read_text().splitlines() if x.strip()]
            ev = pd.DataFrame([r for r in rows if r["kind"] == "eval"])
            long = ev.melt("iter", ["train", "val"], var_name="split", value_name="loss")
            long["split"] = long["split"].map({"train": "train", "val": "validation"})
            line = (
                alt.Chart(long)
                .mark_line(point=True, strokeWidth=2)
                .encode(
                    x=alt.X("iter:Q", title="iteration"),
                    y=alt.Y("loss:Q", title="cross-entropy (nats)", scale=alt.Scale(zero=False)),
                    color=alt.Color(
                        "split:N",
                        scale=alt.Scale(range=["#3b5b92", ACCENT]),
                        legend=alt.Legend(title=None, orient="top-right"),
                    ),
                    tooltip=["split", "iter", alt.Tooltip("loss", format=".3f")],
                )
                .properties(height=320)
            )
            st.altair_chart(line, use_container_width=True)
            st.caption(
                "The bundled model's CPU run. Validation text is the last 10% of the corpus, never trained on."
            )
        else:
            st.info("No training log bundled with this checkpoint.")
    with right:
        st.subheader("Architecture")
        spec = [
            ("Type", "decoder-only transformer, pre-norm"),
            ("Layers", f"{c.n_layer}"),
            ("Heads per layer", f"{c.n_head}, each {c.n_embd // c.n_head} wide"),
            ("Embedding width", f"{c.n_embd}"),
            ("Context", f"{c.block_size} characters"),
            ("Vocabulary", f"{c.vocab_size} characters"),
            ("Parameters", f"{model.num_params():,}"),
            ("Trained for", f"{ckpt.get('iter', 0):,} iterations"),
        ]
        rows = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in spec)
        st.markdown(f"<dl class='mg-spec'>{rows}</dl>", unsafe_allow_html=True)
        st.markdown(
            "<p class='mg-note'>Token and position embeddings, then blocks of causal self-attention and a "
            "GELU MLP with residual connections, then a final LayerNorm and a head that shares weights "
            "with the token embedding. Source on "
            "<a href='https://github.com/hima1323/mini-gpt'>GitHub</a>.</p>",
            unsafe_allow_html=True,
        )


def main() -> None:
    st.set_page_config(page_title="mini-gpt · Shakespeare", page_icon="🪶", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    if not CKPT.exists():
        st.error(f"Checkpoint not found at {CKPT}. Train one, then set MINIGPT_CKPT.")
        st.stop()
    model, tok, ckpt = load(str(CKPT))
    header(model, ckpt)
    view = st.segmented_control(
        "View", ["Write", "Attention", "The model"], default="Write", label_visibility="collapsed"
    )
    if view == "Attention":
        view_attention(model, tok)
    elif view == "The model":
        view_model(model, ckpt)
    else:
        view_write(model, tok)


main()
