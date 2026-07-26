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
plt.rcParams.update({"font.size": 10.5, "axes.grid": True, "grid.alpha": 0.25,
                     "figure.dpi": 110, "legend.frameon": False})


def R(path):
    p = BASE / "results" / path
    return json.load(open(p)) if p.exists() else None


def _clean(ax, sp=("top", "right")):
    for s in sp:
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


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

st.title("Artemis QRC")
st.caption("Quantum reservoir computing for S&P 500 realized-volatility forecasting. "
           "GIC 2026, Phase 3, Track A. Team Artemis.")

tab_over, tab_explore, tab_verify, tab_play = st.tabs(
    ["Overview", "Results explorer", "Live verification", "Reservoir playground"])

# ---------------------------------------------------------------- overview
with tab_over:
    left, right = st.columns([3, 2])
    with left:
        st.subheader("The result, stated plainly")
        st.markdown(
            "In exact simulation the reservoir matches strong classical baselines: the "
            "two-reservoir ensemble (QR2) reaches walk-forward RMSE **0.0174**, statistically "
            "indistinguishable from HAR (Diebold-Mariano p = 0.98). On IBM hardware device "
            "noise inflates the error by nearly 90%. No quantum advantage is claimed. "
            "Everything on this page is generated from the committed result files, and the "
            "Live verification tab recomputes the hardware numbers from the raw device output "
            "in front of you.")
        b = R("baselines/baselines.json")
        if b:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("QR2 exact", f"{b['statevector_deep']['QR2']['RMSE']:.4f}")
            c2.metric("HAR classical", f"{b['classical']['HAR']['RMSE']:.4f}")
            ibm = R("hardware/ibm/ibm_marrakesh_qr2_run_np12_s200_t1_w2_summary.json")
            # Computed from the run summary rather than hardcoded, and referenced against the
            # same run with exact features, which is what isolates the device-noise gap. HAR is
            # a different model on a different footing; it is the wrong denominator here.
            c3.metric("QR2 on IBM", f"{ibm['RMSE_with_hw_points']:.4f}",
                      delta=f"{100 * (ibm['RMSE_with_hw_points'] / ibm['RMSE_exact'] - 1):+.0f}%"
                            " vs exact features",
                      delta_color="inverse")
            c4.metric("Ensemble run spread", "12%", delta="QR1: 20%", delta_color="off")
    with right:
        hero = BASE / "figures" / "paper_figures" / "fig4_ibm_hardware.png"
        if hero.exists():
            st.image(str(hero), caption="QR2 forecast with the 12 months executed on "
                     "ibm_marrakesh overlaid. The scatter off the noiseless line is the "
                     "device-noise gap.")

# ---------------------------------------------------------------- explorer
with tab_explore:
    st.subheader("Cross-surface comparison (matched shallow circuit)")
    cross = R("hardware/cross_surface_shallow.json")
    if cross:
        surfaces = ["statevector", "ionq_sim", "ibm_qpu"]
        labels = ["Statevector\n(no noise)", "IonQ-sim\n(shot noise)", "IBM QPU\n(shot + device)"]
        q1 = [cross["surfaces"][s]["QR1"] for s in surfaces]
        q2 = [cross["surfaces"][s]["QR2"] for s in surfaces]
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        x = np.arange(3)
        w = 0.36
        ax.bar(x - w / 2, q1, w, color=QR1C, label="QR1 (single)", zorder=3)
        ax.bar(x + w / 2, q2, w, color=QR2C, label="QR2 (ensemble)", zorder=3)
        for i in range(3):
            ax.text(x[i] - w / 2, q1[i] + 4e-4, f"{q1[i]:.4f}", ha="center", fontsize=8)
            ax.text(x[i] + w / 2, q2[i] + 4e-4, f"{q2[i]:.4f}", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.5)
        ax.set_ylim(0, max(q1 + q2) * 1.2)
        _clean(ax)
        ax.legend(fontsize=9, ncol=2)
        ax.set_ylabel("walk-forward RMSE (12 mo)")
        st.pyplot(fig, use_container_width=False)
        st.caption("Only the execution surface varies; the circuit is byte-identical. QR2 "
                   "recovers accuracy on the noiseless surfaces and loses it where real "
                   "device noise dominates, which attributes the gap to noise by construction.")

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

    study = st.selectbox("Study", list(PROTOCOL))
    xlab, xscale, q1p, q2p, matched = PROTOCOL[study]
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    partial, allx = [], set()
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
            ax.plot(xs, ys, mk, color=col, ms=9, mfc="white", mec=col, mew=2,
                    label=f"{lab} (1 setting only)")
            partial.append(f"{lab} has one committed point for this study; the marker is the "
                           "whole series, not a truncated line. Re-run the matching script "
                           "under experiments/studies/ to fill in the rest.")
        else:
            ax.plot(xs, ys, mk + "-", color=col, lw=2, ms=7, mfc="white", mec=col, mew=2,
                    label=lab)
        if study in ("shots", "noise"):
            # The sweep alone hides the effect these two studies are about: both curves are
            # nearly flat across the swept range, and what moves is the step off the noiseless
            # value. Draw that value so the panel shows the comparison it is claiming.
            ref = d.get("exact") or d.get("exact_infinite_shots") or d.get("noiseless")
            if ref:
                ax.axhline(ref["RMSE"], color=col, ls="--", lw=1, alpha=0.8)
        allx.update(xs)
        if ticks:
            ax.set_xticks(xs)
            ax.set_xticklabels(ticks)
    if study in ("scaling", "encoding"):
        ax.set_xticks(sorted(allx))  # n and k are integers; no half-qubit sizes on the axis
    ax.set_xlabel(xlab)
    if xscale:
        ax.set_xscale(xscale)
    ax.set_ylabel("RMSE")
    _clean(ax)
    ax.legend(fontsize=9)
    st.pyplot(fig, use_container_width=False)
    st.caption(
        f"Evaluation protocol, QR1: {q1p}. QR2: {q2p}. " +
        ("Matched, so the two curves are directly comparable."
         if matched else
         "**Not matched**: the two models are scored on different subsets of the test months, "
         "so read each curve's own trend and not the vertical gap between them.") +
        (" Dashed lines mark each model's noiseless, infinite-shot RMSE."
         if study in ("shots", "noise") else ""))
    for msg in partial:
        st.warning(msg)

    st.divider()
    st.subheader("Figure gallery")
    tier = st.selectbox("Tier", ["synthesis", "comparisons", "individual", "paper_figures"])
    tier_dir = BASE / "figures" / tier
    figs = sorted(p.name for p in tier_dir.glob("*.png")) if tier_dir.exists() else []
    if figs:
        pick = st.selectbox("Figure", figs)
        st.image(str(tier_dir / pick))

# ---------------------------------------------------------------- verify
with tab_verify:
    st.subheader("Run the verification, right here")
    st.markdown(
        "These buttons run the same two commands the README documents, as subprocesses, and "
        "stream back their output. The first recomputes the classical baselines and the exact "
        "QR1/QR2 headline from scratch. The second loads the raw per-month expectation values "
        "each quantum device returned, redoes the feature gaps, blending, and walk-forward "
        "RMSE for all six hardware runs, and exits non-zero if anything drifts from the "
        "committed summaries.")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Reproduce the headline table (~15 s)"):
            with st.spinner("Running compute_baselines.py"):
                r = subprocess.run([sys.executable, "experiments/compute_baselines.py"],
                                   cwd=BASE, capture_output=True, text=True, timeout=300)
            st.code(r.stdout or r.stderr)
            (st.success if r.returncode == 0 else st.error)(
                "Headline reproduced" if r.returncode == 0 else "Run failed")
    with c2:
        if st.button("Verify hardware from raw device output (~10 s)"):
            with st.spinner("Running verify_hardware.py"):
                r = subprocess.run([sys.executable, "experiments/verify_hardware.py"],
                                   cwd=BASE, capture_output=True, text=True, timeout=300)
            st.code(r.stdout or r.stderr)
            (st.success if r.returncode == 0 else st.error)(
                "All six hardware RMSEs match the committed summaries"
                if r.returncode == 0 else "Mismatch found")

# ---------------------------------------------------------------- playground
with tab_play:
    st.subheader("Drive the exact reservoir")
    st.markdown(
        "The exact density-matrix reservoir recomputes the full 101-month walk-forward "
        "forecast in a few seconds on CPU. Change the physics and watch the forecast move. "
        "The HAR baseline (0.0174) is the line to beat.")
    cc = st.columns(5)
    model = cc[0].radio("Model", ["QR1 (single)", "QR2 (ensemble)"])
    tau = cc[1].slider("Evolution time τ", 2.0, 15.0, 10.0, 0.5)
    hidden = cc[2].slider("Hidden qubits", 1, 5, 5,
                          help="Total qubits n = 3 input + hidden. Capped at n = 8 to keep "
                               "the exact simulation interactive.")
    seed = cc[3].number_input("Seed", 0, 9999, 42)
    if model == "QR2 (ensemble)":
        tau2 = cc[4].slider("Member-2 τ", 2.0, 15.0, 5.0, 0.5)
        seed2 = seed + 1
    else:
        tau2, seed2 = 5.0, seed + 1
    with st.spinner("Evolving the reservoir and refitting 101 walk-forward readouts"):
        pred, m, dm = playground_forecast(model, tau, int(seed), int(hidden), tau2, int(seed2))
    ds = dataset()
    y, mt = ds["y"], ds["min_train"]
    b = R("baselines/baselines.json")
    har = b["classical"]["HAR"]["RMSE"] if b else 0.0174
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("RMSE", f"{m['RMSE']:.5f}", delta=f"{100 * (m['RMSE'] - har) / har:+.1f}% vs HAR",
              delta_color="inverse")
    k2.metric("QLIKE", f"{m['QLIKE']:.4f}")
    k3.metric("MZ slope", f"{m['MZ']['slope']:.3f}")
    k4.metric("DM p vs HAR", f"{dm['p_value']:.3f}",
              help="Large p means statistically indistinguishable from HAR on this sample.")
    fig, ax = plt.subplots(figsize=(11, 3.6))
    dates = [ds["idx"][t] for t in range(mt, len(y))]
    ax.fill_between(dates, 0, y[mt:], color=GREY, alpha=0.15)
    ax.plot(dates, y[mt:], color=INK, lw=1.6, label="realized volatility")
    ax.plot(dates, pred, color=QR2C if "QR2" in model else QR1C, lw=1.4,
            label=f"{model.split()[0]} forecast")
    _clean(ax)
    ax.set_ylabel("monthly realized vol")
    ax.legend(fontsize=9, ncol=2)
    st.pyplot(fig)
    st.caption("Computed live from the reservoir physics; nothing here is precomputed. The "
               "committed headline uses τ = 10 (and 5), seeds 42/43, n = 8.")
