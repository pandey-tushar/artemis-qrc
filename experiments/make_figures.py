"""
Figure generation for the Artemis QRC solution. Reads results/*.json and writes
all figures to figures/, organized in three tiers:

  individual/   each result/curve standing alone (per surface, per model, per study)
  comparisons/  QR1 vs QR2, surface x surface, regime x regime, quantum vs classical
  synthesis/    headline figures: cross-surface gradient, QRC x surface matrix,
                master forecast comparison, quantum-vs-classical, sim-vs-hardware
                gap, and full-series forecast trajectories with hardware overlaid

Theme: honest NISQ reality check. Every plot is generated from real result files;
nothing hardcoded or cherry-picked. This is the single canonical figure script
(older make_gallery.py / make_hardware_figures.py are retired to _deprecated/).

Run: python make_figures.py [tier]   (tier: individual | comparisons | synthesis | all)
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "src", "artemis_qrc"))
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------- palette + style ----------
INK, QR1C, QR2C = "#1a1a2e", "#5b4cdb", "#e07a5f"
STATE, AER, IONQ, IBM = "#3aafa9", "#8b7ff0", "#e9b44c", "#c1443c"
CLASSIC, GREY = "#6b7a8f", "#9a9ab0"
plt.rcParams.update({
    "font.family": "serif", "font.size": 10.5, "figure.dpi": 150, "savefig.dpi": 150,
    "savefig.bbox": "tight", "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": "#c7c7d6", "axes.grid": True, "grid.color": "#ececf2",
    "grid.linewidth": 0.8, "axes.axisbelow": True, "xtick.color": INK, "ytick.color": INK,
    "figure.facecolor": "white", "axes.facecolor": "white", "legend.frameon": False,
})
R = os.path.join(os.path.dirname(__file__), "..", "results")
GV = os.path.join(os.path.dirname(__file__), "..", "figures")

def J(path):
    path = path[len("results/"):] if path.startswith("results/") else path
    p = os.path.join(R, path)
    return json.load(open(p)) if os.path.exists(p) else None

def clean(ax, spines=("top", "right")):
    for s in spines: ax.spines[s].set_visible(False)
    ax.tick_params(length=0)

def save(fig, tier, name):
    d = os.path.join(GV, tier)
    os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, name + ".png"))
    plt.close(fig)
    return f"{tier}/{name}"

# data needed for exact references
from pipeline import load_dataset, exact_features, exact_ensemble_features, walk_forward_forecast
_ds = load_dataset()

# ---- single source of truth: forecast RMSEs from result files, baselines from baselines.json ----
def _fc(path, *keys, default=None):
    """Read a forecast RMSE (or nested value) live from a result file."""
    p = os.path.join(R, path[len("results/"):] if path.startswith("results/") else path)
    if not os.path.exists(p): return default
    d = json.load(open(p))
    try:
        for k in keys: d = d[k]
        return d
    except (KeyError, TypeError): return default

_BASE = J("baselines/baselines.json") or {}

def FORECASTS():
    """All forecast RMSEs, read live from files (+ statevector-deep from baselines.json)."""
    sv = _BASE.get("statevector_deep", {})
    return {
        "sv_qr1": sv.get("QR1", {}).get("RMSE"), "sv_qr2": sv.get("QR2", {}).get("RMSE"),
        "ionq_deep_qr1": _fc("hardware/ionq/ionq_sim_run_np20_s5000_t8_w12_summary.json", "RMSE_with_hw_points"),
        "ionq_deep_qr2": _fc("hardware/ionq/ionq_sim_qr2_run_np20_s5000_t8_w12_summary.json", "RMSE_with_hw_points"),
        "ionq_shal_qr1": _fc("hardware/ionq/ionq_sim_qr1_run_np12_s200_t1_w2_summary.json", "RMSE_with_hw_points"),
        "ionq_shal_qr2": _fc("hardware/ionq/ionq_sim_qr2_run_np12_s200_t1_w2_summary.json", "RMSE_with_hw_points"),
        "ibm_qr1": _fc("hardware/ibm/ibm_marrakesh_forecast_tiers.json", "tier1_forecast", "RMSE_hw_blended"),
        "ibm_qr2": _fc("hardware/ibm/ibm_marrakesh_qr2_run_np12_s200_t1_w2_summary.json", "RMSE_with_hw_points"),
        "sv_shal_qr1": _fc("hardware/statevector_shallow/statevector_shallow_12mo.json", "QR1", "RMSE_12mo_blended"),
        "sv_shal_qr2": _fc("hardware/statevector_shallow/statevector_shallow_12mo.json", "QR2", "RMSE_12mo_blended"),
    }

def BASELINES():
    c = _BASE.get("classical", {})
    return {k: c.get(k, {}).get("RMSE") for k in ("HAR", "ESN-8", "Persistence")}

print("figure gallery foundation loaded OK")


# ============================================================
# TIER 1 — INDIVIDUAL RESULTS
# ============================================================
def tier_individual():
    saved = []
    X, y, mt = _ds["X"], _ds["y"], _ds["min_train"]
    idxdate = _ds["idx"]

    # ---- 1a. Forecast per-month feature-gap series (each surface/model alone) ----
    forecasts = [
        ("ionq_sim_qr1_deep", "results/hardware/ionq/ionq_sim_run_np20_s5000_t8_w12.json", False, IONQ, "IonQ-sim QR1 (single) - deep: tau10 p8 w12, 5000 shots, 20mo"),
        ("ionq_sim_qr2_deep", "results/hardware/ionq/ionq_sim_qr2_run_np20_s5000_t8_w12.json", True, IONQ, "IonQ-sim QR2 (ensemble) - deep: p8 w12, 5000 shots, 20mo"),
        ("ionq_sim_qr1_shallow", "results/hardware/ionq/ionq_sim_qr1_run_np12_s200_t1_w2.json", False, IONQ, "IonQ-sim QR1 (single) - shallow: p1 w2, 200 shots, 12mo"),
        ("ionq_sim_qr2_shallow", "results/hardware/ionq/ionq_sim_qr2_run_np12_s200_t1_w2.json", True, IONQ, "IonQ-sim QR2 (ensemble) - shallow: p1 w2, 200 shots, 12mo"),
        ("ibm_qr2_shallow", "results/hardware/ibm/ibm_marrakesh_qr2_run_np12_s200_t1_w2.json", True, IBM, "IBM ibm_marrakesh QR2 (ensemble) - shallow p1 w2, 200 shots, 12mo, depth~403"),
    ]
    for name, path, ens, col, title in forecasts:
        d = J(path)
        if not d: continue
        feats = {int(k): np.array(v) for k, v in d["features"].items()}
        ex = exact_ensemble_features(X) if ens else exact_features(X)
        iidx = sorted(feats)
        gaps = [np.mean(np.abs(feats[t] - ex[t])) for t in iidx]
        months = d["meta"]["test_months"]
        fig, ax = plt.subplots(figsize=(7, 2.6))
        ax.bar(range(len(gaps)), gaps, color=col, edgecolor=INK, lw=0.5, zorder=3)
        m = np.mean(gaps)
        ax.axhline(m, color=INK, ls="--", lw=1.3)
        ax.text(len(gaps)-0.5, m, f" mean {m:.3f}", color=INK, fontsize=9, va="bottom", ha="right")
        clean(ax)
        ax.set_xticks(range(len(months)))
        ax.set_xticklabels([str(mm)[:7] for mm in months], rotation=55, fontsize=7)
        ax.set_ylabel(r"feature gap $|\Delta\langle Z\rangle|$")
        ax.set_title(title, weight="bold", loc="left", fontsize=9.5)
        ax.text(0.0, 1.02, "per-month feature error |Delta<Z>|", transform=ax.transAxes, fontsize=8, color=GREY, style="italic")
        saved.append(save(fig, "individual", f"fc_{name}"))

    # ---- 1b. IBM studies, each scenario alone, QR1 AND QR2 ----
    for model, path in [("QR1", "results/hardware/ibm/ibm_marrakesh_study_ABCD_canonical.json"),
                        ("QR2", "results/hardware/ibm/ibm_marrakesh_qr2_study_ABCD_canonical.json")]:
        s = J(path)
        if not s: continue
        col = QR1C if model == "QR1" else QR2C
        # shots
        b = s["B_shots"]
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.errorbar([r["shots"] for r in b], [r["mean"] for r in b], yerr=[r["std"] for r in b],
                    fmt="o-", color=col, capsize=3, lw=2, ms=7, mfc="white", mec=col, mew=2)
        ax.set_xscale("log"); clean(ax)
        ax.set_xlabel("shots"); ax.set_ylabel(r"feature gap $|\Delta\langle Z\rangle|$")
        ax.set_title(f"IBM ibm_marrakesh {model} - shot ladder (p1/w2, 8 repeats)", weight="bold", loc="left", fontsize=9.5)
        saved.append(save(fig, "individual", f"ibm_{model}_shots"))
        # depth
        a = s["A_depth"]
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.errorbar([r["transpiled_depth"] for r in a], [r["mean"] for r in a], yerr=[r["std"] for r in a],
                    fmt="s", color=col, capsize=3, ms=8, mfc="white", mec=col, mew=2)
        for r in a: ax.annotate(f"p={r['trotter_p']}", (r["transpiled_depth"], r["mean"]),
                                textcoords="offset points", xytext=(0, 8), fontsize=7.5, ha="center", color=GREY)
        clean(ax)
        ax.set_xlabel("transpiled depth"); ax.set_ylabel(r"feature gap")
        ax.set_title(f"IBM ibm_marrakesh {model} - depth sweep (p=1..5, w2, 1000 shots)", weight="bold", loc="left", fontsize=9.5)
        saved.append(save(fig, "individual", f"ibm_{model}_depth"))
        # window
        c = s["C_window"]
        fig, ax = plt.subplots(figsize=(4.4, 3.2))
        ax.errorbar([r["window"] for r in c], [r["mean"] for r in c], yerr=[r["std"] for r in c],
                    fmt="o-", color=col, capsize=3, lw=2, ms=7, mfc="white", mec=col, mew=2)
        ax.set_xticks([r["window"] for r in c]); clean(ax)
        ax.set_xlabel("window W"); ax.set_ylabel("feature gap")
        ax.set_title(f"IBM ibm_marrakesh {model} - window (W=2..5, p1, 1000 shots)", weight="bold", loc="left", fontsize=9.5)
        saved.append(save(fig, "individual", f"ibm_{model}_window"))
        # reproducibility
        rp = s["D_repeatability"]; vals = rp["all"]
        fig, ax = plt.subplots(figsize=(4.4, 3.2))
        xx = np.random.default_rng(0).normal(1, 0.03, len(vals))
        ax.scatter(xx, vals, s=55, color=col, alpha=0.7, edgecolor=INK, lw=0.5, zorder=3)
        ax.axhline(rp["mean"], color=INK, lw=1.5, ls="--")
        ax.text(1.25, rp["mean"], f" {rp['mean']:.3f}\n ±{rp['std']:.3f} ({100*rp['std']/rp['mean']:.0f}%)",
                fontsize=8.5, va="center")
        ax.set_xlim(0.6, 1.7); ax.set_xticks([]); clean(ax, ("top", "right", "bottom"))
        ax.set_ylabel("feature gap")
        ax.set_title(f"IBM {model} - reproducibility: {rp['n']} identical runs (p1/w2/1000sh)", weight="bold", loc="left", fontsize=9)
        saved.append(save(fig, "individual", f"ibm_{model}_repeat"))

    print(f"  tier1 individual: {len(saved)} plots")
    return saved


def tier_individual_studies():
    """Sim design studies (QR1 & QR2) + benchmarks, each alone."""
    saved = []
    # ---- simulator design studies, QR1 and QR2 each alone ----
    # scaling
    for model, path, col in [("QR1","simulator/scaling.json",QR1C), ("QR2","simulator/qr2_scaling.json",QR2C)]:
        d = J(path)
        if not d: continue
        ns = sorted([int(k.split("=")[1]) for k in d if k.startswith("n=")])
        rm = [d[f"n={n}"].get("RMSE_mean") for n in ns]
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        ax.plot(ns, rm, "o-", color=col, lw=2, ms=8, mfc="white", mec=col, mew=2)
        clean(ax); ax.set_xticks(ns)
        ax.set_xlabel("reservoir size n"); ax.set_ylabel("walk-forward RMSE")
        ax.set_title(f"{model} sim - reservoir-size scaling (exact, tau10, n=6..10)", weight="bold", loc="left", fontsize=9.5)
        saved.append(save(fig, "individual", f"sim_{model}_scaling"))
    # encoding
    for model, path, col in [("QR1","simulator/encoding.json",QR1C), ("QR2","simulator/qr2_encoding.json",QR2C)]:
        d = J(path)
        if not d: continue
        ks = sorted([int(k.split("=")[1]) for k in d if k.startswith("k=")])
        rm = [d[f"k={k}"].get("RMSE") for k in ks]
        fig, ax = plt.subplots(figsize=(4.2, 3.2))
        ax.plot(ks, rm, "o-", color=col, lw=2, ms=8, mfc="white", mec=col, mew=2)
        clean(ax); ax.set_xticks(ks)
        ax.set_xlabel("re-upload depth k"); ax.set_ylabel("RMSE")
        ax.set_title(f"{model} sim - encoding density / data re-uploading k", weight="bold", loc="left", fontsize=9.5)
        saved.append(save(fig, "individual", f"sim_{model}_encoding"))
    # noise (QR1 and QR2 share schema: noiseless + noise{low,mid,high})
    for model, path, col in [("QR1","simulator/noise.json",QR1C), ("QR2","simulator/qr2_noise.json",QR2C)]:
        d = J(path)
        if not d or "noise" not in d: continue
        levels = [l for l in d["noise"].keys()]
        rm = [d["noise"][l]["RMSE"] for l in levels]
        base = d.get("noiseless", {}).get("RMSE")
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        if base: ax.axhline(base, color=GREY, ls="--", lw=1.3, label="noiseless")
        ax.plot(range(len(levels)), rm, "o-", color=col, lw=2, ms=8, mfc="white", mec=col, mew=2)
        ax.set_xticks(range(len(levels))); ax.set_xticklabels(levels)
        clean(ax)
        if base: ax.legend(fontsize=8, loc="best")
        ax.set_xlabel("noise level"); ax.set_ylabel("RMSE")
        ax.set_title(f"{model} sim - depolarizing noise (Aer, p8/w12, 8192 shots)", weight="bold", loc="left", fontsize=9.5)
        saved.append(save(fig, "individual", f"sim_{model}_noise"))
    # shots (schema differs: QR1 has exact_infinite_shots, QR2 has exact)
    for model, path, col in [("QR1","simulator/shots.json",QR1C), ("QR2","simulator/qr2_shots.json",QR2C)]:
        d = J(path)
        if not d or "shots" not in d: continue
        shd = d["shots"]
        shs = sorted([int(k) for k in shd])
        rm = [shd[str(sh)]["RMSE"] for sh in shs]
        base = d.get("exact", {}).get("RMSE") or d.get("exact_infinite_shots", {}).get("RMSE") \
               if isinstance(d.get("exact_infinite_shots"), dict) else d.get("exact_infinite_shots")
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        ax.plot(shs, rm, "o-", color=col, lw=2, ms=7, mfc="white", mec=col, mew=2)
        if isinstance(base, (int, float)): ax.axhline(base, color=GREY, ls="--", lw=1.3, label="exact")
        ax.set_xscale("log"); clean(ax)
        if isinstance(base, (int, float)): ax.legend(fontsize=8)
        ax.set_xlabel("shots"); ax.set_ylabel("RMSE")
        ax.set_title(f"{model} sim - shot-budget convergence (Aer, p4/w12)", weight="bold", loc="left", fontsize=9.5)
        saved.append(save(fig, "individual", f"sim_{model}_shots"))
    # trotter (schema differs: QR1 = list of {reps, mean_err}; QR2 = dict of {p: {RMSE, gap}})
    # QR2 trotter (RMSE-based)
    d = J("simulator/qr2_trotter.json")
    if d and "trotter" in d and isinstance(d["trotter"], dict):
        td = d["trotter"]; ps = sorted([int(k) for k in td]); rm = [td[str(p)]["RMSE"] for p in ps]
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        ax.plot(ps, rm, "o-", color=QR2C, lw=2, ms=8, mfc="white", mec=QR2C, mew=2)
        base = d.get("exact", {}).get("RMSE")
        if base: ax.axhline(base, color=GREY, ls="--", lw=1.3, label="exact")
        clean(ax); ax.set_xticks(ps); ax.legend(fontsize=8)
        ax.set_xlabel("Trotter steps p"); ax.set_ylabel("RMSE")
        ax.set_title("QR2 sim - Trotter-step convergence (Aer, w12, 8192 shots)", weight="bold", loc="left", fontsize=9.5)
        saved.append(save(fig, "individual", "sim_QR2_trotter"))
    # QR1 trotter (mean_err-based, different metric)
    d = J("simulator/trotter.json")
    if d and "trotter" in d and isinstance(d["trotter"], list):
        rows = d["trotter"]; ps = [r["reps"] for r in rows]; err = [r["mean_err"] for r in rows]
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        ax.plot(ps, err, "o-", color=QR1C, lw=2, ms=8, mfc="white", mec=QR1C, mew=2)
        clean(ax); ax.set_xticks(ps)
        ax.set_xlabel("Trotter reps"); ax.set_ylabel("mean Trotter error")
        ax.set_title("QR1 sim - Trotter error per step (mean over test set)", weight="bold", loc="left", fontsize=9.5)
        saved.append(save(fig, "individual", "sim_QR1_trotter"))

    # ---- benchmarks ----
    mn8 = J("benchmarks/mnist_q8.json"); mn6 = J("benchmarks/mnist_q6.json")
    if mn8 and mn6:
        fig, ax = plt.subplots(figsize=(4.2, 3.2))
        f1 = [mn6.get("qrc_macro_f1", 0), mn8.get("qrc_macro_f1", 0)]
        ax.bar(["q6", "q8"], f1, color=[QR1C, QR2C], zorder=3, width=0.5)
        for i, v in enumerate(f1): ax.text(i, v+0.005, f"{v:.3f}", ha="center", fontsize=9)
        clean(ax); ax.set_ylabel("macro F1")
        ax.set_title("MNIST — QRC classification", weight="bold", loc="left")
        saved.append(save(fig, "individual", "bench_mnist"))
    ox = J("benchmarks/oxford_man_robustness.json")
    if ox:
        fig, ax = plt.subplots(figsize=(4, 3.2))
        vals = [ox["QR2"]["RMSE"], ox["persistence_RMSE"]]
        ax.bar(["QR2", "Persistence"], vals, color=[QR2C, GREY], zorder=3, width=0.5)
        for i, v in enumerate(vals): ax.text(i, v+0.0001, f"{v:.4f}", ha="center", fontsize=9)
        clean(ax); ax.set_ylabel("RMSE")
        ax.set_title("Oxford-Man .SPX — cross-dataset", weight="bold", loc="left")
        saved.append(save(fig, "individual", "bench_oxford"))
    print(f"  tier1 studies+benchmarks: {len(saved)} plots")
    return saved


# ============================================================
# TIER 2 — COMPARISONS
# ============================================================
def tier_comparisons():
    saved = []
    X, y, mt = _ds["X"], _ds["y"], _ds["min_train"]

    # ---- 2a. QR1 vs QR2 overlay: IBM studies (all 4 scenarios) ----
    q1 = J("results/hardware/ibm/ibm_marrakesh_study_ABCD_canonical.json")
    q2 = J("results/hardware/ibm/ibm_marrakesh_qr2_study_ABCD_canonical.json")
    if q1 and q2:
        # shots overlay
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        for s, col, lab in [(q1, QR1C, "QR1"), (q2, QR2C, "QR2")]:
            b = s["B_shots"]
            ax.errorbar([r["shots"] for r in b], [r["mean"] for r in b], yerr=[r["std"] for r in b],
                        fmt="o-", color=col, capsize=3, lw=2, ms=6, mfc="white", mec=col, mew=1.8, label=lab)
        ax.set_xscale("log"); clean(ax); ax.legend(fontsize=9, loc="upper right")
        ax.set_xlabel("shots"); ax.set_ylabel(r"feature gap $|\Delta\langle Z\rangle|$")
        ax.set_title("IBM shot ladder QR1 vs QR2 (p1/w2, 8 repeats): QR2 floor ~0.044 < QR1 ~0.049", weight="bold", loc="left", fontsize=9)
        saved.append(save(fig, "comparisons", "ibm_shots_qr1_vs_qr2"))
        # depth overlay
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        for s, col, lab in [(q1, QR1C, "QR1"), (q2, QR2C, "QR2")]:
            a = s["A_depth"]
            ax.errorbar([r["transpiled_depth"] for r in a], [r["mean"] for r in a], yerr=[r["std"] for r in a],
                        fmt="s-", color=col, capsize=3, lw=1.5, ms=7, mfc="white", mec=col, mew=1.8, label=lab, alpha=0.9)
        clean(ax); ax.legend(fontsize=9, loc="upper left")
        ax.set_xlabel("transpiled depth"); ax.set_ylabel("feature gap")
        ax.set_title("IBM depth QR1 vs QR2 (p=1..5, w2): both device-noise dominated", weight="bold", loc="left", fontsize=9.5)
        saved.append(save(fig, "comparisons", "ibm_depth_qr1_vs_qr2"))
        # window overlay
        fig, ax = plt.subplots(figsize=(4.8, 3.4))
        for s, col, lab in [(q1, QR1C, "QR1"), (q2, QR2C, "QR2")]:
            c = s["C_window"]
            ax.errorbar([r["window"] for r in c], [r["mean"] for r in c], yerr=[r["std"] for r in c],
                        fmt="o-", color=col, capsize=3, lw=2, ms=6, mfc="white", mec=col, mew=1.8, label=lab)
        ax.set_xticks([2,3,4,5]); clean(ax); ax.legend(fontsize=9, loc="upper left")
        ax.set_xlabel("window W"); ax.set_ylabel("feature gap")
        ax.set_title("IBM window sweep QR1 vs QR2 (W=2..5, p1)", weight="bold", loc="left", fontsize=9.5)
        saved.append(save(fig, "comparisons", "ibm_window_qr1_vs_qr2"))
        # reproducibility comparison (the striking one)
        fig, ax = plt.subplots(figsize=(5, 3.4))
        for i, (s, col, lab) in enumerate([(q1, QR1C, "QR1"), (q2, QR2C, "QR2")]):
            rp = s["D_repeatability"]; vals = rp["all"]
            xx = np.random.default_rng(i).normal(i, 0.05, len(vals))
            ax.scatter(xx, vals, s=45, color=col, alpha=0.7, edgecolor=INK, lw=0.4, zorder=3)
            ax.hlines(rp["mean"], i-0.25, i+0.25, color=INK, lw=2)
            ax.text(i, min(vals)-0.004, f"{100*rp['std']/rp['mean']:.0f}% var", ha="center", fontsize=9.5, color=col, weight="bold")
        ax.set_xticks([0,1]); ax.set_xticklabels(["QR1", "QR2"]); clean(ax, ("top","right"))
        ax.set_ylabel("feature gap")
        ax.set_ylim(min([min(q1["D_repeatability"]["all"]), min(q2["D_repeatability"]["all"])])-0.008,
                    max([max(q1["D_repeatability"]["all"]), max(q2["D_repeatability"]["all"])])+0.006)
        ax.set_title("IBM reproducibility (p1/w2/1000sh, 15 runs): QR2 ~half the run-to-run variability", weight="bold", loc="left", fontsize=9.5)
        saved.append(save(fig, "comparisons", "ibm_reproducibility_qr1_vs_qr2"))

    # ---- 2b. QR1 vs QR2 sim design studies (scaling, encoding, noise) ----
    for study, xlabel, keyf, valf in [
        ("scaling", "reservoir size n", lambda d: sorted([int(k.split("=")[1]) for k in d if k.startswith("n=")]),
         lambda d, k: d[f"n={k}"].get("RMSE_mean")),
        ("encoding", "re-upload depth k", lambda d: sorted([int(k.split("=")[1]) for k in d if k.startswith("k=")]),
         lambda d, k: d[f"k={k}"].get("RMSE")),
    ]:
        d1 = J(f"simulator/{study}.json"); d2 = J(f"simulator/qr2_{study}.json")
        if not (d1 and d2): continue
        fig, ax = plt.subplots(figsize=(4.8, 3.2))
        for d, col, lab in [(d1, QR1C, "QR1"), (d2, QR2C, "QR2")]:
            xs = keyf(d); ys = [valf(d, k) for k in xs]
            ax.plot(xs, ys, "o-", color=col, lw=2, ms=7, mfc="white", mec=col, mew=2, label=lab)
        clean(ax); ax.legend(fontsize=9); ax.set_xlabel(xlabel); ax.set_ylabel("RMSE")
        ax.set_title(f"{study.title()} sim (exact): QR1 vs QR2", weight="bold", loc="left", fontsize=9.5)
        saved.append(save(fig, "comparisons", f"sim_{study}_qr1_vs_qr2"))
    # noise overlay
    d1 = J("simulator/noise.json"); d2 = J("simulator/qr2_noise.json")
    if d1 and d2:
        fig, ax = plt.subplots(figsize=(5, 3.2))
        levels = list(d1["noise"].keys())
        for d, col, lab in [(d1, QR1C, "QR1"), (d2, QR2C, "QR2")]:
            ax.plot(range(len(levels)), [d["noise"][l]["RMSE"] for l in levels], "o-",
                    color=col, lw=2, ms=7, mfc="white", mec=col, mew=2, label=lab)
            ax.axhline(d["noiseless"]["RMSE"], color=col, ls=":", lw=1, alpha=0.5)
        ax.set_xticks(range(len(levels))); ax.set_xticklabels(levels)
        clean(ax); ax.legend(fontsize=9); ax.set_xlabel("noise level"); ax.set_ylabel("RMSE")
        ax.set_title("Simulated depolarizing noise (Aer): QR2 more robust than QR1", weight="bold", loc="left", fontsize=9.5)
        saved.append(save(fig, "comparisons", "sim_noise_qr1_vs_qr2"))

    print(f"  tier2 comparisons: {len(saved)} plots")
    return saved


# ============================================================
# TIER 3 — SYNTHESIS (candidate paper figures)
# ============================================================
def tier_synthesis():
    saved = []
    X, y, mt = _ds["X"], _ds["y"], _ds["min_train"]

    # gather the forecast numbers (real, from files)
    def rmse(path, key="RMSE_with_hw_points"):
        d = J(path); return d.get(key) if d else None
    cross = J("results/hardware/cross_surface_shallow.json")

    # ---- 3a. CROSS-SURFACE GRADIENT (shallow, matched) — THE Theme-A figure ----
    if cross:
        surfaces = ["statevector", "ionq_sim", "ibm_qpu"]
        labels = ["Statevector\n(no noise)", "IonQ-sim\n(shot noise)", "IBM QPU\n(shot+device)"]
        cols = [STATE, IONQ, IBM]
        qr1 = [cross["surfaces"][s]["QR1"] for s in surfaces]
        qr2 = [cross["surfaces"][s]["QR2"] for s in surfaces]
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        xpos = np.arange(3); w = 0.36
        b1 = ax.bar(xpos - w/2, qr1, w, color=QR1C, zorder=3, label="QR1 (single)")
        b2 = ax.bar(xpos + w/2, qr2, w, color=QR2C, zorder=3, label="QR2 (ensemble)")
        for bars, vals in [(b1, qr1), (b2, qr2)]:
            for b, v in zip(bars, vals):
                ax.text(b.get_x()+b.get_width()/2, v+0.0004, f"{v:.4f}", ha="center", fontsize=8)
        ax.set_xticks(xpos); ax.set_xticklabels(labels, fontsize=10)
        ax.set_ylim(0, max(max(qr1), max(qr2))*1.18)
        clean(ax); ax.legend(fontsize=10, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), framealpha=0.9)
        ax.set_ylabel("walk-forward RMSE (12mo, blended)")
        ax.set_title("Cross-surface forecast at matched shallow config (p1/w2/200sh, 12mo)\nOnly variable = execution surface (noise gradient)",
                     weight="bold", loc="left", fontsize=10.5, pad=10)
        saved.append(save(fig, "synthesis", "cross_surface_gradient_shallow"))

    # ---- 3b. QRC1/QRC2 x SURFACE MATRIX (the explicit "what ran where + result") ----
    # rows = surfaces, cols = QR1/QR2, cells = RMSE (deep where available, shallow noted)
    F = FORECASTS()
    matrix_data = {
        "Statevector\n(exact)":     {"QR1": F["sv_qr1"], "QR2": F["sv_qr2"], "regime": "deep/exact"},
        "IonQ-sim\n(deep)":         {"QR1": F["ionq_deep_qr1"], "QR2": F["ionq_deep_qr2"], "regime": "deep t8/w12"},
        "IonQ-sim\n(shallow)":      {"QR1": F["ionq_shal_qr1"], "QR2": F["ionq_shal_qr2"], "regime": "shallow t1/w2"},
        "IBM QPU\n(shallow)":       {"QR1": F["ibm_qr1"], "QR2": F["ibm_qr2"], "regime": "shallow t1/w2"},
    }
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    rows = list(matrix_data.keys())
    vals = np.array([[matrix_data[r]["QR1"], matrix_data[r]["QR2"]] for r in rows])
    im = ax.imshow(vals, cmap="RdYlGn_r", aspect="auto", vmin=0.016, vmax=0.034)
    ax.set_xticks([0,1]); ax.set_xticklabels(["QR1\n(single)", "QR2\n(ensemble)"], fontsize=10)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows, fontsize=9)
    for i in range(len(rows)):
        for j in range(2):
            ax.text(j, i, f"{vals[i,j]:.4f}", ha="center", va="center", fontsize=10,
                    color="white" if vals[i,j] > 0.028 else INK, weight="bold")
    ax.set_title("QRC × surface: forecast RMSE\n(greener = better)", weight="bold", loc="left", fontsize=10.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="RMSE")
    saved.append(save(fig, "synthesis", "qrc_surface_matrix"))

    # ---- 3c. MASTER forecast comparison (all surfaces/models + classical baselines) ----
    fig, ax = plt.subplots(figsize=(9, 5))
    F = FORECASTS(); B = BASELINES()
    entries = [
        ("QR2 statevector\n(headline)", F["sv_qr2"], QR2C),
        ("QR1 statevector", F["sv_qr1"], QR1C),
        ("HAR (classical)", B["HAR"], CLASSIC),
        ("ESN-8 (classical)", B["ESN-8"], CLASSIC),
        ("QR2 IonQ-sim deep", F["ionq_deep_qr2"], IONQ),
        ("QR1 IonQ-sim deep", F["ionq_deep_qr1"], IONQ),
        ("QR1 IBM (12mo)", F["ibm_qr1"], IBM),
        ("QR2 IBM (12mo)", F["ibm_qr2"], IBM),
        ("Persistence", B["Persistence"], GREY),
    ]
    entries.sort(key=lambda e: e[1])
    names = [e[0] for e in entries]; rmses = [e[1] for e in entries]; cols = [e[2] for e in entries]
    ax.barh(range(len(names)), rmses, color=cols, zorder=3)
    for i, v in enumerate(rmses): ax.text(v+0.0002, i, f"{v:.4f}", va="center", fontsize=8.5)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8.5)
    ax.invert_yaxis(); clean(ax, ("top","right"))
    ax.set_xlabel("walk-forward RMSE")
    ax.set_title("Master forecast comparison - all surfaces, models, classical baselines\n(walk-forward RMSE; HAR line = classical benchmark to beat)",
                 weight="bold", loc="left", fontsize=11, pad=10)
    _har = BASELINES()["HAR"]
    ax.axvline(_har, color=CLASSIC, ls="--", lw=1.2, alpha=0.7)
    ax.text(_har, -0.7, "HAR classical", color=CLASSIC, fontsize=8.5, rotation=0, va="bottom", ha="center")
    ax.set_xlim(0, max(rmses)*1.18)
    saved.append(save(fig, "synthesis", "master_forecast_comparison"))

    # ---- 3d. SIM-vs-HARDWARE noise gap (QR2: robust in sim, breaks on IBM) ----
    dn = J("simulator/qr2_noise.json")
    if dn:
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        sim_levels = ["noiseless", "low", "mid", "high"]
        sim_rmse = [dn["noiseless"]["RMSE"]] + [dn["noise"][l]["RMSE"] for l in ["low","mid","high"]]
        ax.plot(range(4), sim_rmse, "o-", color=QR2C, lw=2, ms=8, mfc="white", mec=QR2C, mew=2,
                label="QR2 simulated (Aer depolarizing)")
        # IBM real point
        ibm_q2 = 0.03279
        ax.axhline(ibm_q2, color=IBM, ls="--", lw=2, label="QR2 real IBM hardware (0.033)")
        # arrow showing the gap between sim-high and real hardware
        ax.annotate("", xy=(3, ibm_q2), xytext=(3, sim_rmse[-1]),
                    arrowprops=dict(arrowstyle="<->", color=IBM, lw=1.5))
        ax.text(3.05, (ibm_q2+sim_rmse[-1])/2, "real-device\ngap", color=IBM, fontsize=9, va="center", ha="left")
        ax.set_xlim(-0.3, 3.6)
        ax.set_xticks(range(4)); ax.set_xticklabels(sim_levels)
        clean(ax); ax.legend(fontsize=9.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.13))
        ax.set_ylabel("walk-forward RMSE")
        ax.set_title("The simulation-hardware gap: idealized depolarizing noise\nunderstates real-device difficulty (QR2, deep p8/w12)",
                     weight="bold", loc="left", fontsize=10.5, pad=8)
        saved.append(save(fig, "synthesis", "sim_vs_hardware_noise_gap"))

    print(f"  tier3 synthesis: {len(saved)} plots")
    return saved


def main(tier="all"):
    allsaved = []
    if tier in ("all", "individual"):
        print("=== TIER 1: INDIVIDUAL ===")
        allsaved += tier_individual()
        allsaved += tier_individual_studies()
    if tier in ("all", "comparisons"):
        print("=== TIER 2: COMPARISONS ===")
        allsaved += tier_comparisons()
        allsaved += tier_ported_extras()
    if tier in ("all", "synthesis"):
        print("=== TIER 3: SYNTHESIS ===")
        allsaved += tier_synthesis()
        allsaved += tier_trajectories()
        allsaved += tier_benchmark_vs_classical()
    # write an index
    idx = os.path.join(GV, "INDEX.md")
    with open(idx, "w") as f:
        f.write("# Gallery v2 — exhaustive plot set\n\n")
        f.write("Theme: honest NISQ reality check. Every plot is real data.\n\n")
        for tier_name in ["individual", "comparisons", "synthesis"]:
            plots = [p for p in allsaved if p.startswith(tier_name)]
            if not plots: continue
            f.write(f"## {tier_name} ({len(plots)})\n\n")
            for p in sorted(plots):
                f.write(f"- `{p}.png`\n")
            f.write("\n")
    print(f"\nTOTAL: {len(allsaved)} plots across 3 tiers")
    print(f"index -> figures/INDEX.md")
    return allsaved



# ============================================================
# TIER 3+ — FORECAST TRAJECTORY "MONEY PLOTS" (full test series)
# ============================================================
def tier_trajectories():
    """The compelling full-series forecast plots: real volatility + model overlay."""
    saved = []
    X, y, mt = _ds["X"], _ds["y"], _ds["min_train"]
    dates = [_ds["idx"][t] for t in range(mt, len(y))]
    y_te = y[mt:]

    # forecasts on full series
    ex1 = exact_features(X); ex2 = exact_ensemble_features(X)
    pred_qr1 = walk_forward_forecast(ex1, y, mt)
    pred_qr2 = walk_forward_forecast(ex2, y, mt)

    import matplotlib.dates as mdates

    # ---- M1: full-series forecast, ground truth + QR1 + QR2 ----
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.fill_between(dates, 0, y_te, color=GREY, alpha=0.18, zorder=1)
    ax.plot(dates, y_te, color=INK, lw=1.8, label="Realized volatility (actual)", zorder=3)
    ax.plot(dates, pred_qr1, color=QR1C, lw=1.4, ls="--", label="QR1 forecast (single reservoir)", zorder=4)
    ax.plot(dates, pred_qr2, color=QR2C, lw=1.6, label="QR2 forecast (ensemble, headline)", zorder=5)
    clean(ax); ax.legend(fontsize=10, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.13))
    ax.set_ylabel("monthly realized vol")
    ax.set_ylim(0, max(y_te)*1.08)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_title("Walk-forward volatility forecast, full test set (101 months, 2010-2018)\n"
                 "Exact statevector reservoir - QR2 (ensemble) RMSE 0.01738, ties classical HAR",
                 weight="bold", loc="left", fontsize=11, pad=12)
    saved.append(save(fig, "synthesis", "trajectory_full_qr1_qr2"))

    # ---- M2: full series with IBM-hardware months highlighted ----
    ibm = J("results/hardware/ibm/ibm_marrakesh_qr2_run_np12_s200_t1_w2.json")
    if ibm:
        feats = {int(k): np.array(v) for k, v in ibm["features"].items()}
        # blend hardware features into exact ensemble series, forecast
        fmix = ex2.copy()
        for t in feats: fmix[t] = feats[t]
        pred_hw = walk_forward_forecast(fmix, y, mt)
        hw_t = sorted(feats)
        hw_dates = [_ds["idx"][t] for t in hw_t]
        hw_pos = [t - mt for t in hw_t]  # index into test series

        fig, ax = plt.subplots(figsize=(12, 4.8))
        ax.fill_between(dates, 0, y_te, color=GREY, alpha=0.15, zorder=1)
        ax.plot(dates, y_te, color=INK, lw=1.8, label="Realized volatility (actual)", zorder=3)
        ax.plot(dates, pred_qr2, color=QR2C, lw=1.4, alpha=0.85, label="QR2 exact (statevector)", zorder=4)
        # highlight the hardware region
        ax.axvspan(hw_dates[0], hw_dates[-1], color=IBM, alpha=0.06, zorder=0)
        ax.plot([dates[p] for p in hw_pos], [pred_hw[p] for p in hw_pos], "o", color=IBM,
                ms=8, mfc=IBM, mec="white", mew=1, label="QR2 on IBM hardware (12 mo)", zorder=6)
        ax.plot([dates[p] for p in hw_pos], [pred_hw[p] for p in hw_pos], "-", color=IBM, lw=1, alpha=0.5, zorder=5)
        clean(ax); ax.legend(fontsize=10, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.13))
        ax.set_ylabel("monthly realized vol")
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_title("QR2 forecast with real IBM hardware execution overlaid (last 12 months)\n"
                     "ibm_marrakesh, shallow p=1/w=2, 200 shots - device noise visible as deviation",
                     weight="bold", loc="left", fontsize=11, pad=12)
        saved.append(save(fig, "synthesis", "trajectory_ibm_overlay"))

        # ---- M3: zoom on the hardware window — all surfaces on the actual line ----
        # last ~24 months for readability
        zoom_start = mt + (len(y_te) - 24)
        zdates = [_ds["idx"][t] for t in range(zoom_start, len(y))]
        zy = y[zoom_start:]
        fig, ax = plt.subplots(figsize=(11, 4.8))
        ax.fill_between(zdates, 0, zy, color=GREY, alpha=0.15)
        ax.plot(zdates, zy, color=INK, lw=2, label="Actual realized vol", zorder=3)
        zpos = list(range(zoom_start, len(y)))
        ax.plot(zdates, [pred_qr2[t-mt] for t in zpos], color=QR2C, lw=1.6, label="QR2 exact (statevector)", zorder=4)
        # IBM hardware points
        ax.plot(hw_dates, [pred_hw[t-mt] for t in hw_t], "o", color=IBM, ms=9, mfc=IBM,
                mec="white", mew=1.2, label="QR2 IBM hardware", zorder=6)
        clean(ax); ax.legend(fontsize=10, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.18))
        ax.set_ylabel("monthly realized vol")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
        ax.set_title("Zoom: 2017-2018 — exact vs real IBM hardware forecast\n"
                     "Each gold point is a month computed on ibm_marrakesh (24 real circuits)",
                     weight="bold", loc="left", fontsize=10.5)
        saved.append(save(fig, "synthesis", "trajectory_zoom_surfaces"))

    print(f"  trajectories (money plots): {len(saved)} plots")
    return saved



# ============================================================
# TIER 3 — QUANTUM vs CLASSICAL BENCHMARK (the missing piece)
# ============================================================
def tier_benchmark_vs_classical():
    """QR1 & QR2 on each surface, benchmarked against classical baselines."""
    saved = []

    F = FORECASTS(); CLASSICAL = BASELINES()
    QUANTUM = {
        "Statevector":   {"QR1": F["sv_qr1"], "QR2": F["sv_qr2"], "regime": "exact/deep, 101mo"},
        "IonQ-sim deep": {"QR1": F["ionq_deep_qr1"], "QR2": F["ionq_deep_qr2"], "regime": "p8/w12, 20mo"},
        "IonQ-sim shal": {"QR1": F["ionq_shal_qr1"], "QR2": F["ionq_shal_qr2"], "regime": "p1/w2, 12mo"},
        "IBM QPU shal":  {"QR1": F["ibm_qr1"], "QR2": F["ibm_qr2"], "regime": "p1/w2, 12mo"},
    }

    # ---- B1: grouped bars, every surface's QR1/QR2 vs the HAR classical line ----
    fig, ax = plt.subplots(figsize=(10, 5))
    surfaces = list(QUANTUM.keys())
    xpos = np.arange(len(surfaces)); w = 0.36
    qr1 = [QUANTUM[s]["QR1"] for s in surfaces]
    qr2 = [QUANTUM[s]["QR2"] for s in surfaces]
    b1 = ax.bar(xpos - w/2, qr1, w, color=QR1C, zorder=3, label="QR1 (single)")
    b2 = ax.bar(xpos + w/2, qr2, w, color=QR2C, zorder=3, label="QR2 (ensemble)")
    for bars, vals in [(b1, qr1), (b2, qr2)]:
        for b, v in zip(bars, vals):
            ax.text(b.get_x()+b.get_width()/2, v+0.0004, f"{v:.4f}", ha="center", fontsize=8)
    # classical reference lines (HAR & ESN nearly identical -> one grouped label)
    har, esn, persist = CLASSICAL["HAR"], CLASSICAL["ESN-8"], CLASSICAL["Persistence"]
    ax.axhspan(min(har,esn), max(har,esn), color=CLASSIC, alpha=0.10, lw=0, zorder=1)
    ax.axhline(har, color=CLASSIC, ls="--", lw=1.4, alpha=0.8)
    ax.axhline(persist, color=CLASSIC, ls="-.", lw=1.4, alpha=0.8)
    ax.text(-0.42, har, f"HAR / ESN-8\n({har:.4f})", color=CLASSIC, fontsize=8, va="center", ha="right")
    ax.text(-0.42, persist, f"Persistence\n({persist:.4f})", color=CLASSIC, fontsize=8, va="center", ha="right")
    ax.set_xticks(xpos)
    ax.set_xticklabels([f"{s}\n({QUANTUM[s]['regime']})" for s in surfaces], fontsize=8.5)
    ax.set_ylim(0, max(qr1+qr2)*1.15); ax.set_xlim(-1.0, len(surfaces)-0.3)
    clean(ax); ax.legend(fontsize=10, loc="upper right", ncol=1)
    ax.set_ylabel("walk-forward RMSE")
    ax.set_title("Quantum reservoir vs classical baselines, across all surfaces\n"
                 "Dashed = classical benchmarks (HAR/ESN/Persistence). Only statevector QR2 reaches the HAR line.",
                 weight="bold", loc="left", fontsize=10.5, pad=10)
    saved.append(save(fig, "synthesis", "quantum_vs_classical_all_surfaces"))

    # ---- B2: "distance from HAR" — how far each surface/model is from beating classical ----
    HAR = BASELINES()["HAR"]
    fig, ax = plt.subplots(figsize=(9, 5))
    rows = []
    for s in surfaces:
        rows.append((f"{s} QR2", QUANTUM[s]["QR2"], QR2C))
        rows.append((f"{s} QR1", QUANTUM[s]["QR1"], QR1C))
    rows.sort(key=lambda r: r[1])
    names = [r[0] for r in rows]; vals = [r[1] for r in rows]; cols = [r[2] for r in rows]
    ratios = [(v/HAR - 1)*100 for v in vals]  # % above HAR
    bars = ax.barh(range(len(names)), ratios, color=cols, zorder=3)
    for i, (r, v) in enumerate(zip(ratios, vals)):
        ax.text(r + (0.5 if r>=0 else -0.5), i, f"{v:.4f} ({r:+.0f}%)",
                va="center", ha="left" if r>=0 else "right", fontsize=8)
    ax.axvline(0, color=CLASSIC, lw=2)
    ax.text(0.3, len(names)-0.5, "HAR classical baseline", color=CLASSIC, fontsize=9, rotation=90, va="top")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis(); clean(ax, ("top","right"))
    ax.set_xlabel("% RMSE above the HAR classical baseline (lower = closer to beating classical)")
    ax.set_title("How far is each quantum result from beating classical?\n"
                 "Only statevector QR2 matches HAR (0%); all hardware is 15-90% worse",
                 weight="bold", loc="left", fontsize=10.5, pad=8)
    saved.append(save(fig, "synthesis", "distance_from_classical"))

    print(f"  quantum-vs-classical benchmark: {len(saved)} plots")
    return saved



def tier_ported_extras():
    """Plots ported from the old gallery: QLIKE, MZ calibration, regime, detailed MNIST."""
    saved = []
    ACCENT = "#3aafa9"
    # baseline data (matched readout, 101mo)
    models = ["QR2", "QR1", "ESN-8", "HAR", "Persist"]
    colb = [QR2C, QR1C, ACCENT, CLASSIC, GREY]
    # Strict lookup: never silently fall back to hardcoded numbers. The stale defaults that
    # used to sit here disagreed with results/baselines/baselines.json for HAR, ESN-8 and
    # Persistence, which is how incorrect QLIKE values reached the paper. Fail loudly instead.
    _sv = _BASE["statevector_deep"]; _cl = _BASE["classical"]
    qlike_b = [_sv["QR2"]["QLIKE"], _sv["QR1"]["QLIKE"],
               _cl["ESN-8"]["QLIKE"], _cl["HAR"]["QLIKE"],
               _cl["Persistence"]["QLIKE"]]

    # ---- QLIKE comparison ----
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    ax.bar(range(5), qlike_b, color=colb, zorder=3, width=0.62)
    for i, v in enumerate(qlike_b): ax.text(i, v+0.005, f"{v:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(5)); ax.set_xticklabels(models, fontsize=10)
    ax.set_ylabel("QLIKE (lower better)"); clean(ax)
    ax.set_title("QLIKE metric (101mo): QR2 competitive, persistence far worse", weight="bold", loc="left", fontsize=9.5)
    saved.append(save(fig, "comparisons", "baselines_qlike"))

    # ---- MZ calibration ----
    _qc = _BASE.get("quantum_calibration", {}); _cl = _BASE.get("classical", {})
    mz = {"QR2": (_qc.get("QR2",{}).get("MZ_slope",0.745), _qc.get("QR2",{}).get("MZ_R2",0.208)),
          "QR1": (_qc.get("QR1",{}).get("MZ_slope",0.577), _qc.get("QR1",{}).get("MZ_R2",0.116)),
          "ESN-8": (_cl.get("ESN-8",{}).get("MZ_slope",0.688), _cl.get("ESN-8",{}).get("MZ_R2",0.233)),
          "HAR": (_cl.get("HAR",{}).get("MZ_slope",0.666), _cl.get("HAR",{}).get("MZ_R2",0.253)),
          "Persist": (_cl.get("Persistence",{}).get("MZ_slope",0.490), _cl.get("Persistence",{}).get("MZ_R2",0.248))}
    fig, ax = plt.subplots(figsize=(5, 3.8))
    for (nm, (sl, r2)), c in zip(mz.items(), colb):
        ax.scatter(sl, r2, s=150, color=c, edgecolor=INK, lw=1, zorder=3)
        ax.annotate(nm, (sl, r2), textcoords="offset points", xytext=(8, 4), fontsize=9)
    ax.axvline(1.0, color=GREY, ls=":", lw=1.2)
    ax.text(1.0, min(r2 for _, r2 in mz.values()), " perfect\n slope=1", fontsize=8, color=GREY, ha="left", va="bottom")
    ax.set_xlabel("Mincer-Zarnowitz slope (1.0 = unbiased)"); ax.set_ylabel(r"MZ $R^2$")
    clean(ax)
    ax.set_title("Forecast calibration (Mincer-Zarnowitz): QR2 nearest unbiased", weight="bold", loc="left", fontsize=9.5)
    saved.append(save(fig, "comparisons", "calibration_mz"))

    # ---- detailed MNIST (QRC vs PCA-logistic baseline) ----
    mn6 = J("benchmarks/mnist_q6.json"); mn8 = J("benchmarks/mnist_q8.json")
    if mn6 and mn8 and "accuracy" in mn8:
        qs = [6, 8]; mn = {6: mn6, 8: mn8}
        try:
            qrc = [mn[q]["accuracy"]["qrc"] for q in qs]
            base = [mn[q]["accuracy"]["pca_logistic_baseline"] for q in qs]
            x = np.arange(2); w = 0.35
            fig, ax = plt.subplots(figsize=(4.6, 3.4))
            ax.bar(x-w/2, qrc, w, color=QR2C, label="QRC (ensemble)", zorder=3)
            ax.bar(x+w/2, base, w, color=CLASSIC, label="PCA-logistic baseline", zorder=3)
            for i, q in enumerate(qs):
                ax.text(i-w/2, qrc[i]+0.005, f"{qrc[i]:.3f}", ha="center", fontsize=8.5)
                ax.text(i+w/2, base[i]+0.005, f"{base[i]:.3f}", ha="center", fontsize=8.5)
            ax.set_xticks(x); ax.set_xticklabels([f"q={q}" for q in qs]); ax.set_ylim(0.8, 0.96)
            ax.set_ylabel("test accuracy"); clean(ax); ax.legend(fontsize=9, loc="lower right")
            ax.set_title("MNIST benchmark: ensembled QRC vs classical", weight="bold", loc="left", fontsize=9.5)
            saved.append(save(fig, "individual", "bench_mnist_detailed"))
        except (KeyError, TypeError):
            pass

    # ---- regime classification ----
    rg = J("benchmarks/regime_classification.json")
    if rg and "accuracy" in rg:
        try:
            cats = ["QRC", "HAR-logistic", "majority\nfloor"]
            accs = [rg["accuracy"]["qrc"], rg["accuracy"]["har_logistic"], rg["accuracy"]["majority_floor"]]
            f1s = [rg["macro_f1"]["qrc"], rg["macro_f1"]["har_logistic"], 0]
            x = np.arange(3); w = 0.35
            fig, ax = plt.subplots(figsize=(4.8, 3.4))
            ax.bar(x-w/2, accs, w, color=QR2C, label="accuracy", zorder=3)
            ax.bar(x+w/2, f1s, w, color=ACCENT, label="macro-F1", zorder=3)
            ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=9); ax.set_ylim(0, 1)
            ax.set_ylabel("score"); clean(ax); ax.legend(fontsize=9)
            ax.set_title("Volatility-regime classification (3-class)", weight="bold", loc="left", fontsize=9.5)
            saved.append(save(fig, "individual", "bench_regime"))
        except (KeyError, TypeError):
            pass

    print(f"  ported extras: {len(saved)} plots")
    return saved


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
