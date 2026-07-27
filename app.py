"""
Interactive demo for the Artemis QRC solution (GIC 2026, Phase 3, Track A).

Reads the committed result files in results/, runs the same verification commands the
README documents, and lets you drive the exact reservoir live. Optional; not a challenge
deliverable. Run with:

    streamlit run app.py
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE / "src" / "artemis_qrc"))

from pipeline import (load_dataset, exact_features, exact_ensemble_features,  # noqa: E402
                      walk_forward_forecast, walk_forward_windows, diebold_mariano)
from metrics import summarise  # noqa: E402

INK, QR1C, QR2C = "#1a1a2e", "#5b4cdb", "#e07a5f"
STATE, IONQ, IBMC, CLASSIC, GREY = "#3aafa9", "#e9b44c", "#c1443c", "#6b7a8f", "#9a9ab0"
RULE, MUTE = "#d5d7de", "#6b6f80"  # gridline grey and secondary-text grey; legible on white
plt.rcParams.update({"font.size": 10.5, "axes.grid": True, "grid.alpha": 0.25,
                     "figure.dpi": 110, "legend.frameon": False,
                     "figure.facecolor": "white", "axes.facecolor": "white",
                     "savefig.facecolor": "white",
                     "axes.axisbelow": True, "axes.labelsize": 9.5, "axes.labelpad": 8,
                     "axes.edgecolor": RULE, "axes.linewidth": 0.9,
                     "axes.labelcolor": MUTE, "text.color": INK,
                     "xtick.color": INK, "ytick.color": MUTE,
                     "xtick.labelsize": 9.5, "ytick.labelsize": 9,
                     "grid.color": RULE, "grid.linewidth": 0.8,
                     "legend.fontsize": 9, "legend.borderaxespad": 0,
                     "legend.handlelength": 1.6, "legend.columnspacing": 1.4,
                     "lines.solid_capstyle": "round"})
# One panel geometry for every chart in the app. Authored at the width of the content
# column: Streamlit stretches a figure to its container, so a narrower figure gets upscaled
# and the type grows with it. At this width it renders about 1:1 and the labels stay the
# size they were set to.
FIG_W, FIG_H = 11.2, 3.9


def R(path):
    p = BASE / "results" / path
    return json.load(open(p)) if p.exists() else None


def _panel(ax, unit, ncol=2, bottom=0.52, grid="y"):
    """The house style: no box, faint y-grid, and a header band carrying the unit on the left
    and the legend on the right. Margins are in inches, so panels of different widths still
    line up and the header can never be clipped or land on the data."""
    fig = ax.figure
    w, h = fig.get_size_inches()
    L, Rm, T = 0.66 / w, 1 - 0.10 / w, 1 - 0.52 / h  # left / right / top in axes fractions
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, pad=5)
    ax.grid(False)
    if grid:
        ax.grid(True, axis=grid, color=RULE, lw=0.8)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(plt.MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
    fig.subplots_adjust(left=L, right=Rm, top=T, bottom=bottom / h)
    fig.text(L, 1 - 0.24 / h, unit, fontsize=9, color=MUTE, va="center")
    hs, ls = ax.get_legend_handles_labels()
    if hs:
        fig.legend(hs, ls, loc="center right", ncol=ncol, frameon=False,
                   bbox_to_anchor=(Rm, 1 - 0.24 / h))


@st.cache_data
def dataset():
    ds = load_dataset()
    return ds


@st.cache_data
def har_predictions():
    ds = dataset()
    X, y, mt = ds["X"], ds["y"], ds["min_train"]
    preds = np.zeros(len(y) - mt)
    for i, (te, ti) in enumerate(walk_forward_windows(len(y), mt, 1)):
        A = np.hstack([np.ones((te, 1)), X[:te]])
        coef, _, _, _ = np.linalg.lstsq(A, y[:te], rcond=None)
        preds[i] = np.hstack([[1], X[ti[0]]]) @ coef
    return preds


@st.cache_data(show_spinner=False)
def playground_forecast(model, tau, seed, hidden, tau2, seed2):
    ds = dataset()
    X, y, mt = ds["X"], ds["y"], ds["min_train"]
    if model == "QR2 (ensemble)":
        feats = exact_ensemble_features(X, taus=(tau, tau2), seeds=(seed, seed2), n_hidden=hidden)
    else:
        feats = exact_features(X, n_hidden=hidden, tau=tau, seed=seed)
    pred = walk_forward_forecast(feats, y, mt)
    m = summarise(y[mt:], pred)
    dm = diebold_mariano(y[mt:], pred, har_predictions())
    return pred, m, dm


st.set_page_config(page_title="Artemis QRC", page_icon=None, layout="wide")


def _backdrop():
    """A faint circuit diagram behind the page: five qubit wires, the TFIM's nearest-neighbour
    couplings as vertical connectors, single-qubit gates as squares, and the partial trace on
    the hidden register as the terminating arc. Same object the whole app is about, drawn at
    an opacity where it reads as texture rather than as a figure."""
    wires = [96, 168, 240, 312, 384]           # y of each qubit line
    cols = list(range(150, 1440, 118))         # x of each circuit column
    # (column index, wire index) for gates, and (column, upper wire) for two-qubit couplings.
    gates = [(0, 0), (0, 2), (1, 1), (2, 3), (3, 0), (4, 4), (5, 2), (6, 1),
             (7, 3), (8, 0), (9, 2), (10, 4)]
    links = [(1, 0), (2, 1), (4, 2), (5, 0), (6, 3), (8, 1), (9, 3), (10, 0)]
    p = [f'<line x1="60" y1="{y}" x2="1500" y2="{y}" stroke="{MUTE}" stroke-width="1.1"/>'
         for y in wires]
    for c, w in links:                          # coupling: dot - line - dot
        x, y1, y2 = cols[c], wires[w], wires[w + 1]
        p.append(f'<line x1="{x}" y1="{y1}" x2="{x}" y2="{y2}" stroke="{QR1C}" '
                 f'stroke-width="1.4"/>')
        p += [f'<circle cx="{x}" cy="{yy}" r="4.6" fill="{QR1C}"/>' for yy in (y1, y2)]
    for c, w in gates:
        x, y = cols[c], wires[w]
        p.append(f'<rect x="{x - 15}" y="{y - 15}" width="30" height="30" rx="7" '
                 f'fill="none" stroke="{QR2C}" stroke-width="1.6"/>')
    for y in wires[3:]:                         # traced-out register, drawn as a meter arc
        p.append(f'<path d="M1476 {y + 9} a17 17 0 1 1 34 0" fill="none" stroke="{MUTE}" '
                 f'stroke-width="1.4"/>')
    return ('<div class="qc-backdrop"><svg viewBox="0 0 1560 470" '
            'xmlns="http://www.w3.org/2000/svg">' + "".join(p) + "</svg></div>")


# Typography, spacing and rhythm only. No colours are set, so both Streamlit themes keep
# their own palette; everything below inherits the theme's text and surface colours.
st.markdown("""<style>
/* Backdrop: fixed, non-interactive, masked so it fades out before the content starts
   competing with it. Low enough opacity to sit under either theme. */
.qc-backdrop {position: fixed; top: 0; left: 0; right: 0; z-index: 0;
    pointer-events: none; opacity: 0.11; overflow: hidden;
    -webkit-mask-image: linear-gradient(to bottom, #000 0%, #000 30%, transparent 100%);
    mask-image: linear-gradient(to bottom, #000 0%, #000 30%, transparent 100%);}
.qc-backdrop svg {display: block; width: 100%; height: auto;}
.block-container {position: relative; z-index: 1;}
.block-container {padding-top: 4rem; padding-bottom: 4rem;
    max-width: 1500px; margin-left: auto; margin-right: auto;}
h1 {letter-spacing: -0.025em; font-weight: 700; margin-bottom: 0.1rem;}
h3 {font-size: 1.18rem !important; letter-spacing: -0.01em; font-weight: 600;
    padding-top: 0 !important; margin-bottom: 0.35rem;}
h5 {font-size: 0.95rem !important; letter-spacing: 0.04em; text-transform: uppercase;
    opacity: 0.65; font-weight: 600; padding: 0 !important; margin-bottom: 0.2rem;}
[data-testid="stTabs"] [data-baseweb="tab-list"] {gap: 1.8rem; margin-bottom: 0.6rem;}
[data-testid="stTabs"] [data-baseweb="tab"] {padding-left: 0; padding-right: 0;}
[data-testid="stTabs"] [data-baseweb="tab"] p {font-size: 1.0rem; font-weight: 500;}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 12px;}
[data-testid="stMetricValue"] {font-size: 1.75rem; font-weight: 600; letter-spacing: -0.02em;}
[data-testid="stMetricLabel"] p {font-size: 0.78rem; letter-spacing: 0.05em;
    text-transform: uppercase; opacity: 0.62;}
[data-testid="stMetricDelta"] {font-size: 0.8rem;}
[data-testid="stCaptionContainer"] p {line-height: 1.55;}
.lede p {font-size: 1.05rem; line-height: 1.68;}
</style>""", unsafe_allow_html=True)
st.markdown(_backdrop(), unsafe_allow_html=True)

st.title("Artemis QRC")
st.caption("Quantum reservoir computing for S&P 500 realized-volatility forecasting. "
           "GIC 2026, Phase 3, Track A. Team Artemis.")

tab_over, tab_explore, tab_verify, tab_play = st.tabs(
    ["Overview", "Results explorer", "Live verification", "Reservoir playground"])

# ---------------------------------------------------------------- overview
with tab_over:
    # Centred, because the hero card is taller than the paragraph and top-aligning the two
    # leaves a hole under the text.
    left, right = st.columns([1, 1.12], gap="large", vertical_alignment="center")
    with left:
        st.subheader("The result, stated plainly")
        st.markdown(
            "<div class='lede'>\n\n"
            "In exact simulation the reservoir matches strong classical baselines: the "
            "two-reservoir ensemble (QR2) reaches walk-forward RMSE **0.0174**, statistically "
            "indistinguishable from HAR (Diebold-Mariano p = 0.98). On IBM hardware device "
            "noise inflates the error by nearly 90%. No quantum advantage is claimed. "
            "Everything on this page is generated from the committed result files, and the "
            "Live verification tab recomputes the hardware numbers from the raw device output "
            "in front of you."
            "\n\n</div>", unsafe_allow_html=True)
    with right:
        hero = BASE / "figures" / "paper_figures" / "fig4_ibm_hardware.png"
        if hero.exists():
            with st.container(border=True):
                st.image(str(hero))
                st.caption("QR2 forecast with the 12 months executed on ibm_marrakesh "
                           "overlaid. The scatter off the noiseless line is the device-noise "
                           "gap.")

    b = R("baselines/baselines.json")
    if b:
        st.divider()
        st.markdown("##### Headline numbers")
        st.caption("Walk-forward RMSE unless noted; lower is better. Read from the committed "
                   "result files.")
        ibm = R("hardware/ibm/ibm_marrakesh_qr2_run_np12_s200_t1_w2_summary.json")
        # Computed from the run summary rather than hardcoded, and referenced against the
        # same run with exact features, which is what isolates the device-noise gap. HAR is
        # a different model on a different footing; it is the wrong denominator here.
        tiles = [
            ("QR2 exact", f"{b['statevector_deep']['QR2']['RMSE']:.4f}", None, "normal",
             "statevector, no device noise",
             "Two-reservoir ensemble, statevector-exact, 101-month walk-forward test set."),
            ("HAR classical", f"{b['classical']['HAR']['RMSE']:.4f}", None, "normal",
             "the baseline to beat",
             "Heterogeneous autoregressive baseline on the same 101-month test set."),
            ("QR2 on IBM", f"{ibm['RMSE_with_hw_points']:.4f}",
             f"{100 * (ibm['RMSE_with_hw_points'] / ibm['RMSE_exact'] - 1):+.0f}%"
             " vs exact features", "inverse", "ibm_marrakesh, 12 months substituted in",
             "Same run scored with the 12 hardware months substituted in, compared against "
             "the exact-feature run rather than HAR."),
            ("Ensemble run spread", "12%", "QR1: 20%", "off", "run-to-run, QR2 against QR1",
             "Run-to-run spread for QR2; the single-reservoir QR1 figure is shown underneath."),
        ]
        for col, (lab, val, dl, dc, note, tip) in zip(st.columns(4, gap="medium"), tiles):
            with col.container(border=True):
                st.metric(lab, val, delta=dl, delta_color=dc, help=tip)
                st.caption(note)

# ---------------------------------------------------------------- explorer
with tab_explore:
    st.subheader("Cross-surface comparison (matched shallow circuit)")
    cross = R("hardware/cross_surface_shallow.json")
    if cross:
        surfaces = ["statevector", "ionq_sim", "ibm_qpu"]
        labels = ["Statevector\n(no noise)", "IonQ-sim\n(shot noise)", "IBM QPU\n(shot + device)"]
        q1 = [cross["surfaces"][s]["QR1"] for s in surfaces]
        q2 = [cross["surfaces"][s]["QR2"] for s in surfaces]
        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
            x, w, gap = np.arange(3), 0.28, 0.02
            ax.bar(x - w / 2 - gap, q1, w, color=QR1C, label="QR1 (single)", zorder=3)
            ax.bar(x + w / 2 + gap, q2, w, color=QR2C, label="QR2 (ensemble)", zorder=3)
            hi = max(q1 + q2)
            for i in range(3):
                ax.text(x[i] - w / 2 - gap, q1[i] + hi * 0.03, f"{q1[i]:.4f}", ha="center",
                        fontsize=8.5, color=QR1C)
                ax.text(x[i] + w / 2 + gap, q2[i] + hi * 0.03, f"{q2[i]:.4f}", ha="center",
                        fontsize=8.5, color=QR2C)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=9.5)
            ax.set_xlim(-0.62, 2.62)
            ax.set_ylim(0, hi * 1.18)
            _panel(ax, "walk-forward RMSE (12 mo)", bottom=0.72)
            st.pyplot(fig)
            st.caption("Only the execution surface varies; the circuit is byte-identical. QR2 "
                       "recovers accuracy on the noiseless surfaces and loses it where real "
                       "device noise dominates, which attributes the gap to noise by "
                       "construction.")

    st.divider()
    st.subheader("Design studies, QR1 against QR2")

    # How each committed study was evaluated, read off the scripts that wrote the JSONs
    # (experiments/studies/). The shots and noise sweeps subsample the test months on a
    # different stride for QR1 and QR2, so within those two panels the vertical gap between
    # the curves is not a like-for-like model comparison and must not be read as one.
    PROTOCOL = {
        "scaling":  ("reservoir size n", None,
                     "full walk-forward, exact, mean of seeds 42 and 7",
                     "full walk-forward, exact ensemble", True),
        "encoding": ("re-upload depth k", None,
                     "full walk-forward, exact", "full walk-forward, exact ensemble", True),
        "shots":    ("shots", "log",
                     "every 3rd test month", "every 6th test month", False),
        "noise":    ("depolarising noise level", None,
                     "every 4th test month", "every 6th test month", False),
    }

    def series(d, study):
        """(x values, y values, tick labels or None) for one model's study JSON."""
        if not d:
            return None
        if study == "scaling":
            ks = sorted(int(k.split("=")[1]) for k in d if k.startswith("n="))
            return ks, [d[f"n={k}"]["RMSE_mean"] for k in ks], None
        if study == "encoding":
            ks = sorted(int(k.split("=")[1]) for k in d if k.startswith("k="))
            return ks, [d[f"k={k}"]["RMSE"] for k in ks], None
        if study == "shots" and "shots" in d:
            shs = sorted(int(k) for k in d["shots"])
            return shs, [d["shots"][str(s)]["RMSE"] for s in shs], None
        if study == "noise" and "noise" in d:
            lv = ["low", "mid", "high"]
            return list(range(3)), [d["noise"][l]["RMSE"] for l in lv], lv
        return None

    s1, _ = st.columns([1, 3])
    study = s1.selectbox("Study", list(PROTOCOL),
                         help="Each study sweeps one design knob and rescores the forecast. "
                              "The evaluation protocol is spelled out under the figure.")
    xlab, xscale, q1p, q2p, matched = PROTOCOL[study]
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    partial, allx, drew_ref = [], set(), False
    for d, col, lab, mk in [(R(f"simulator/{study}.json"), QR1C, "QR1", "o"),
                            (R(f"simulator/qr2_{study}.json"), QR2C, "QR2", "s")]:
        s = series(d, study)
        if not s:
            continue
        xs, ys, ticks = s
        if len(xs) < 2:
            # A single measured setting is not a curve. Draw it as a lone marker so the panel
            # cannot be misread as a trend, and say so below the figure. The study scripts
            # write their JSON incrementally, so an interrupted sweep lands here.
            ax.plot(xs, ys, mk, color=col, ms=8.5, mfc="white", mec=col, mew=2, zorder=3,
                    label=f"{lab} (1 setting only)")
            partial.append(f"{lab} has one committed point for this study; the marker is the "
                           "whole series, not a truncated line. Re-run the matching script "
                           "under experiments/studies/ to fill in the rest.")
        else:
            ax.plot(xs, ys, mk + "-", color=col, lw=1.8, ms=6.5, mfc="white", mec=col, mew=1.8,
                    zorder=3, label=lab)
        if study in ("shots", "noise"):
            # The sweep alone hides the effect these two studies are about: both curves are
            # nearly flat across the swept range, and what moves is the step off the noiseless
            # value. Draw that value so the panel shows the comparison it is claiming.
            ref = d.get("exact") or d.get("exact_infinite_shots") or d.get("noiseless")
            if ref:
                ax.axhline(ref["RMSE"], color=col, ls=(0, (5, 3)), lw=1.1, alpha=0.8, zorder=2)
                drew_ref = True
        allx.update(xs)
        if ticks:
            ax.set_xticks(xs)
            ax.set_xticklabels(ticks)
    if study in ("scaling", "encoding"):
        ax.set_xticks(sorted(allx))  # n and k are integers; no half-qubit sizes on the axis
    if drew_ref:
        # One proxy entry, so the dashed lines are named on the figure and not only in the
        # caption. Grey because there is one per model and they share a meaning.
        ax.plot([], [], ls=(0, (5, 3)), lw=1.1, color=GREY, label="noiseless reference")
    ax.set_xlabel(xlab)
    if xscale:
        ax.set_xscale(xscale)
    ax.margins(x=0.09, y=0.18)
    _panel(ax, "RMSE", ncol=3, bottom=0.72)
    with st.container(border=True):
        st.pyplot(fig)
        st.caption(
            f"Evaluation protocol, QR1: {q1p}. QR2: {q2p}. " +
            ("Matched, so the two curves are directly comparable."
             if matched else
             "**Not matched**: the two models are scored on different subsets of the test "
             "months, so read each curve's own trend and not the vertical gap between them.") +
            (" Dashed lines mark each model's noiseless, infinite-shot RMSE."
             if study in ("shots", "noise") else ""))
        for msg in partial:
            st.warning(msg)

    st.divider()
    st.subheader("Figure gallery")
    st.caption("The committed PNGs under figures/, browsable by tier.")
    g1, g2 = st.columns([1, 2])
    tier = g1.selectbox("Tier", ["synthesis", "comparisons", "individual", "paper_figures"],
                        help="Each tier is one subdirectory of figures/.")
    tier_dir = BASE / "figures" / tier
    figs = sorted(p.name for p in tier_dir.glob("*.png")) if tier_dir.exists() else []
    if figs:
        pick = g2.selectbox("Figure", figs, help=f"{len(figs)} figures in this tier.")
        with st.container(border=True):
            st.image(str(tier_dir / pick))

# ---------------------------------------------------------------- verify
with tab_verify:
    st.subheader("Run the verification, right here")
    st.markdown(
        "<div class='lede'>\n\n"
        "These buttons run the same two commands the README documents, as subprocesses, and "
        "stream back their output. The first recomputes the classical baselines and the exact "
        "QR1/QR2 headline from scratch. The second loads the raw per-month expectation values "
        "each quantum device returned, redoes the feature gaps, blending, and walk-forward "
        "RMSE for all six hardware runs, and exits non-zero if anything drifts from the "
        "committed summaries."
        "\n\n</div>", unsafe_allow_html=True)
    st.write("")
    st.markdown("##### Two checks")
    # (card title, script, blurb, button label, ok message, fail message)
    CHECKS = [
        ("Headline table", "experiments/compute_baselines.py",
         "Recomputes the classical baselines and the exact QR1/QR2 headline from scratch.",
         "Reproduce the headline table (~15 s)", "Headline reproduced", "Run failed"),
        ("Hardware audit", "experiments/verify_hardware.py",
         "Re-derives all six hardware RMSEs from the raw per-month device output.",
         "Verify hardware from raw device output (~10 s)",
         "All six hardware RMSEs match the committed summaries", "Mismatch found"),
    ]
    for i, (col, (title, script, blurb, btn, ok, bad)) in enumerate(
            zip(st.columns(2, gap="large"), CHECKS), start=1):
        with col.container(border=True):
            st.markdown(f"**{i} · {title}**")
            st.caption(blurb)
            st.code(f"python {script}", language="bash")
            if st.button(btn, use_container_width=True, type="primary", key=script,
                         help="Runs as a subprocess in this checkout; its output appears "
                              "below and the exit code decides pass or fail."):
                with st.spinner(f"Running {Path(script).name}"):
                    r = subprocess.run([sys.executable, script], cwd=BASE,
                                       capture_output=True, text=True, timeout=300)
                st.code(r.stdout or r.stderr)
                (st.success if r.returncode == 0 else st.error)(
                    ok if r.returncode == 0 else bad)
            else:
                st.caption("Output appears here once the run finishes.")

# ---------------------------------------------------------------- playground
with tab_play:
    st.subheader("Drive the exact reservoir")
    st.markdown(
        "<div class='lede'>\n\n"
        "The exact density-matrix reservoir recomputes the full 101-month walk-forward "
        "forecast in a few seconds on CPU. Change the physics and watch the forecast move. "
        "The HAR baseline (0.0174) is the line to beat."
        "\n\n</div>", unsafe_allow_html=True)
    st.write("")
    # Controls, scores and forecast live in one card so the tab reads as a single instrument
    # panel rather than three stacked widgets.
    with st.container(border=True):
        st.markdown("##### Reservoir")
        cc = st.columns([1.25, 1, 1, 0.9, 1], gap="medium")
        model = cc[0].radio("Model", ["QR1 (single)", "QR2 (ensemble)"],
                            help="QR1 is one reservoir; QR2 blends two with different τ and "
                                 "seed.")
        tau = cc[1].slider("Evolution time τ", 2.0, 15.0, 10.0, 0.5,
                           help="Total evolution time per timestep in U = exp(-iHτ).")
        hidden = cc[2].slider("Hidden qubits", 1, 5, 5,
                              help="Total qubits n = 3 input + hidden. Capped at n = 8 to keep "
                                   "the exact simulation interactive.")
        seed = cc[3].number_input("Seed", 0, 9999, 42,
                                  help="Draws the random reservoir couplings.")
        if model == "QR2 (ensemble)":
            tau2 = cc[4].slider("Member-2 τ", 2.0, 15.0, 5.0, 0.5,
                                help="Evolution time for the second ensemble member; its seed "
                                     "is the first seed plus one.")
            seed2 = seed + 1
        else:
            # Held in place, disabled, so the control row does not reflow when the model
            # changes. QR1 ignores it either way.
            cc[4].slider("Member-2 τ", 2.0, 15.0, 5.0, 0.5, disabled=True,
                         help="Used by QR2 (ensemble) only.")
            tau2, seed2 = 5.0, seed + 1

        with st.spinner("Evolving the reservoir and refitting 101 walk-forward readouts"):
            pred, m, dm = playground_forecast(model, tau, int(seed), int(hidden),
                                              tau2, int(seed2))
        ds = dataset()
        y, mt = ds["y"], ds["min_train"]
        b = R("baselines/baselines.json")
        har = b["classical"]["HAR"]["RMSE"] if b else 0.0174

        st.divider()
        st.markdown("##### Scores on the 101-month walk-forward")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("RMSE", f"{m['RMSE']:.5f}",
                  delta=f"{100 * (m['RMSE'] - har) / har:+.1f}% vs HAR", delta_color="inverse")
        k2.metric("QLIKE", f"{m['QLIKE']:.4f}",
                  help="Patton (2011) asymmetric loss on variances; 0 is a perfect forecast.")
        k3.metric("MZ slope", f"{m['MZ']['slope']:.3f}",
                  help="Mincer-Zarnowitz regression slope; 1.0 is an unbiased forecast.")
        k4.metric("DM p vs HAR", f"{dm['p_value']:.3f}",
                  help="Large p means statistically indistinguishable from HAR on this sample.")

        st.divider()
        fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
        dates = [ds["idx"][t] for t in range(mt, len(y))]
        ax.fill_between(dates, 0, y[mt:], color=GREY, alpha=0.12, lw=0)
        ax.plot(dates, y[mt:], color=INK, lw=1.5, label="realized volatility")
        ax.plot(dates, pred, color=QR2C if "QR2" in model else QR1C, lw=1.8,
                label=f"{model.split()[0]} forecast")
        ax.set_xlim(dates[0], dates[-1])
        ax.set_ylim(bottom=0)
        _panel(ax, "monthly realized volatility", bottom=0.42)
        st.pyplot(fig)
        st.caption("Computed live from the reservoir physics; nothing here is precomputed. The "
                   "committed headline uses τ = 10 (and 5), seeds 42/43, n = 8.")
