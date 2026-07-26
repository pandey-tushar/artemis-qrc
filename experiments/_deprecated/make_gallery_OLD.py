"""
Full visual gallery — one plot for EVERY result we have generated.

These are for internal review (a complete visual picture of all results), saved to
figures/gallery/. The curated subset used in the paper lives in figures/ (see
make_figures.py). Same cohesive design system as the paper figures.

Run: python make_gallery.py
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "src", "artemis_qrc"))
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, QUANTUM, QUANTUM2 = "#1a1a2e", "#5b4cdb", "#8b7ff0"
CLASSIC, ACCENT, GOLD, GREY = "#e07a5f", "#3aafa9", "#e9b44c", "#9a9ab0"
plt.rcParams.update({
    "font.family": "serif", "font.size": 11, "figure.dpi": 200, "savefig.dpi": 200,
    "savefig.bbox": "tight", "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": "#c7c7d6", "axes.grid": True, "grid.color": "#e6e6ef",
    "grid.linewidth": 0.9, "axes.axisbelow": True, "xtick.color": INK, "ytick.color": INK,
    "figure.facecolor": "white", "axes.facecolor": "white",
})
R = os.path.join(os.path.dirname(__file__), "..", "results")
G = os.path.join(os.path.dirname(__file__), "..", "figures", "gallery")
os.makedirs(G, exist_ok=True)

def clean(ax, sp=("top", "right")):
    for s in sp: ax.spines[s].set_visible(False)
    ax.tick_params(length=0)

def jload(p): return json.load(open(os.path.join(R, p)))

from pipeline import (load_dataset, exact_features, exact_ensemble_features,
                      walk_forward_forecast, walk_forward_windows)
from readout import PolynomialRidgeReadout
ds = load_dataset(); X = ds["X"]; y = ds["y"]; mt = ds["min_train"]; idx = ds["idx"]; y_te = y[mt:]
saved = []

# ========== G1: NOISE study ==========
nz = jload("simulator/noise.json")
levels = ["noiseless", "low", "mid", "high"]
rmses = [nz["noiseless"]["RMSE"]] + [nz["noise"][l]["RMSE"] for l in ["low","mid","high"]]
rates = ["0", "1e-3", "5e-3", "1e-2"]
fig, ax = plt.subplots(figsize=(4.2, 3.2))
cols = [ACCENT] + [QUANTUM]*3
ax.bar(range(4), rmses, color=cols, zorder=3)
ax.axhline(nz["noiseless"]["RMSE"], color=ACCENT, ls="--", lw=1.4)
ax.set_xticks(range(4)); ax.set_xticklabels([f"{l}\n({r})" for l,r in zip(levels,rates)], fontsize=9)
ax.set_ylabel("walk-forward RMSE"); ax.set_ylim(0.018, 0.0225)
ax.set_title("Depolarizing noise — modest, rate-independent", weight="bold", loc="left", fontsize=11)
clean(ax); plt.savefig(f"{G}/g01_noise.png"); plt.close(); saved.append("g01_noise")

# ========== G2: TROTTER study (error vs reps, dual with gate count) ==========
tr = jload("simulator/trotter.json")["trotter"]
reps = [t["reps"] for t in tr]; mean_err = [t["mean_err"] for t in tr]
gates = [t["two_qubit_gates_per_step"] for t in tr]
fig, ax = plt.subplots(figsize=(4.4, 3.2)); ax2 = ax.twinx()
l1, = ax.plot(reps, mean_err, "o-", color=QUANTUM, lw=2.2, ms=7, mfc="white", mec=QUANTUM, mew=2, label="mean feature error")
l2, = ax2.plot(reps, gates, "s--", color=CLASSIC, lw=1.8, ms=6, label="2-qubit gates/step")
ax.set_xlabel("Trotter steps  $p$"); ax.set_ylabel("mean feature error", color=QUANTUM)
ax2.set_ylabel("2-qubit gates / step", color=CLASSIC)
ax.tick_params(axis="y", colors=QUANTUM); ax2.tick_params(axis="y", colors=CLASSIC)
ax.set_title("Trotter cost — deep circuits needed at $\\tau{=}10$", weight="bold", loc="left", fontsize=11)
clean(ax); clean(ax2, sp=("top",)); ax.grid(False); ax2.grid(False)
ax.legend(handles=[l1,l2], loc="center right", frameon=False, fontsize=9)
plt.savefig(f"{G}/g02_trotter.png"); plt.close(); saved.append("g02_trotter")

# ========== G3: BASELINE comparison (grouped bars, RMSE + QLIKE) ==========
models = ["QR2", "QR1", "ESN-8", "HAR", "Persist"]
rmse_b = [0.01738, 0.01897, 0.01745, 0.01740, 0.01942]
qlike_b = [0.4145, 0.4484, 0.3988, 0.4073, 0.6877]
colb = [QUANTUM, QUANTUM2, ACCENT, CLASSIC, GREY]
fig, ax = plt.subplots(figsize=(5.2, 3.2))
bars = ax.bar(range(5), rmse_b, color=colb, zorder=3, width=0.62)
ax.axhline(0.01740, color=CLASSIC, ls=":", lw=1.3)
for i,(v) in enumerate(rmse_b):
    ax.text(i, v+0.00004, f"{v:.4f}", ha="center", fontsize=8.5, color=INK)
ax.set_xticks(range(5)); ax.set_xticklabels(models, fontsize=10)
ax.set_ylabel("walk-forward RMSE"); ax.set_ylim(0.016, 0.020)
ax.set_title("QR2 ties HAR / ESN, beats persistence (matched readout)", weight="bold", loc="left", fontsize=10.5)
clean(ax); plt.savefig(f"{G}/g03_baselines_rmse.png"); plt.close(); saved.append("g03_baselines_rmse")

# QLIKE companion
fig, ax = plt.subplots(figsize=(5.2, 3.2))
ax.bar(range(5), qlike_b, color=colb, zorder=3, width=0.62)
ax.set_xticks(range(5)); ax.set_xticklabels(models, fontsize=10)
ax.set_ylabel("QLIKE (lower better)")
ax.set_title("QLIKE — QR2 competitive; persistence far worse", weight="bold", loc="left", fontsize=10.5)
clean(ax); plt.savefig(f"{G}/g04_baselines_qlike.png"); plt.close(); saved.append("g04_baselines_qlike")

# ========== G5: MZ calibration (slope vs R2 scatter) ==========
mz = {"QR2":(0.745,0.208),"QR1":(0.577,0.116),"ESN-8":(0.688,0.233),"HAR":(0.666,0.253),"Persist":(0.490,0.248)}
fig, ax = plt.subplots(figsize=(4.2, 3.4))
for (nm,(sl,r2)),c in zip(mz.items(), colb):
    ax.scatter(sl, r2, s=140, color=c, edgecolor=INK, lw=1, zorder=3)
    ax.annotate(nm, (sl,r2), (sl+0.012,r2+0.004), fontsize=9)
ax.axvline(1.0, color=GREY, ls=":", lw=1.2); ax.text(1.0, 0.11, "perfect\nslope=1", fontsize=8, color=GREY, ha="center")
ax.set_xlabel("Mincer–Zarnowitz slope"); ax.set_ylabel("MZ $R^2$")
ax.set_title("Forecast calibration", weight="bold", loc="left", fontsize=11)
clean(ax); plt.savefig(f"{G}/g05_calibration.png"); plt.close(); saved.append("g05_calibration")

# ========== G6: MNIST QRC vs baseline (grouped) ==========
mn = {6: jload("benchmarks/mnist_q6.json"), 8: jload("benchmarks/mnist_q8.json")}
qs = [6,8]; qrc = [mn[q]["accuracy"]["qrc"] for q in qs]; base = [mn[q]["accuracy"]["pca_logistic_baseline"] for q in qs]
x = np.arange(2); w=0.35
fig, ax = plt.subplots(figsize=(4.2, 3.2))
ax.bar(x-w/2, qrc, w, color=QUANTUM, label="QRC (ensemble)", zorder=3)
ax.bar(x+w/2, base, w, color=CLASSIC, label="PCA-logistic baseline", zorder=3)
for i,q in enumerate(qs):
    ax.text(i-w/2, qrc[i]+0.005, f"{qrc[i]:.3f}", ha="center", fontsize=8.5)
    ax.text(i+w/2, base[i]+0.005, f"{base[i]:.3f}", ha="center", fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels([f"q={q}" for q in qs]); ax.set_ylim(0.8, 0.96)
ax.set_ylabel("test accuracy")
ax.set_title("MNIST — ensembled QRC beats classical", weight="bold", loc="left", fontsize=11)
ax.legend(frameon=False, fontsize=9, loc="lower right"); clean(ax)
plt.savefig(f"{G}/g06_mnist.png"); plt.close(); saved.append("g06_mnist")

# ========== G7: REGIME classification ==========
rg = jload("benchmarks/regime_classification.json")
cats = ["QRC", "HAR-logistic", "majority\nfloor"]
accs = [rg["accuracy"]["qrc"], rg["accuracy"]["har_logistic"], rg["accuracy"]["majority_floor"]]
f1s = [rg["macro_f1"]["qrc"], rg["macro_f1"]["har_logistic"], np.nan]
x = np.arange(3); w=0.35
fig, ax = plt.subplots(figsize=(4.4, 3.2))
ax.bar(x-w/2, accs, w, color=QUANTUM, label="accuracy", zorder=3)
ax.bar(x+w/2, [0 if np.isnan(v) else v for v in f1s], w, color=ACCENT, label="macro-F1", zorder=3)
ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=9); ax.set_ylim(0, 1)
ax.set_ylabel("score")
ax.set_title("Volatility-regime classification", weight="bold", loc="left", fontsize=11)
ax.legend(frameon=False, fontsize=9); clean(ax)
plt.savefig(f"{G}/g07_regime.png"); plt.close(); saved.append("g07_regime")

# ========== G8: OXFORD-MAN robustness ==========
ox = jload("benchmarks/oxford_man_robustness.json")
fig, ax = plt.subplots(figsize=(3.8, 3.2))
vals = [ox["QR2"]["RMSE"], ox["persistence_RMSE"]]
ax.bar([0,1], vals, color=[QUANTUM, GREY], zorder=3, width=0.55)
for i,v in enumerate(vals): ax.text(i, v+0.00005, f"{v:.5f}", ha="center", fontsize=9)
ax.set_xticks([0,1]); ax.set_xticklabels(["QR2", "Persistence"])
ax.set_ylabel("RMSE"); ax.set_ylim(0, max(vals)*1.2)
ax.set_title("Oxford-Man .SPX — QR2 beats persistence", weight="bold", loc="left", fontsize=10.5)
clean(ax); plt.savefig(f"{G}/g08_oxford.png"); plt.close(); saved.append("g08_oxford")

# ========== G9: IonQ forecast overlay (blended hardware points) ==========
ck = jload("hardware/ionq/ionq_sim_run_np20_s5000_t8_w12.json")
feats = {int(k):np.array(v) for k,v in ck["features"].items()}
ex = exact_features(X); feats_mix = ex.copy()
for t in feats: feats_mix[t] = feats[t]
pred_hw = walk_forward_forecast(feats_mix, y, mt)
pred_ex = walk_forward_forecast(ex, y, mt)
d = idx[mt:]
fig, ax = plt.subplots(figsize=(7.2, 3.0))
ax.plot(d, y_te, color=INK, lw=2, label="Realised volatility", zorder=3)
ax.plot(d, pred_ex, color=ACCENT, lw=1.8, ls="--", label="Exact reservoir", zorder=4)
ax.plot(d, pred_hw, color=QUANTUM, lw=1.8, ls=(0,(3,2)), label="IonQ-blended (20 pts)", zorder=5)
# mark the IonQ months
ion_months = [idx[t] for t in sorted(feats)]
for m in ion_months: ax.axvline(m, color=GOLD, alpha=0.12, lw=3, zorder=1)
clean(ax); ax.margins(x=0.005)
ax.set_ylabel("monthly RV")
ax.set_title("IonQ execution — hardware-computed months (gold) vs exact", weight="bold", loc="left", fontsize=11)
ax.legend(loc="upper right", frameon=False, fontsize=9, ncol=3)
plt.savefig(f"{G}/g09_ionq_forecast.png"); plt.close(); saved.append("g09_ionq_forecast")

# ========== G10: IonQ depth/points comparison (the runs we did) ==========
runs = [("4-pt pilot", 2064, 0.0207), ("12-pt", 4080, 0.0327), ("20-pt (primary)", 4080, 0.0268)]
fig, ax = plt.subplots(figsize=(4.6, 3.2))
names = [r[0] for r in runs]; rmses_r = [r[2] for r in runs]
ax.bar(range(3), rmses_r, color=[QUANTUM2, QUANTUM2, QUANTUM], zorder=3, width=0.6)
ax.axhline(0.0190, color=ACCENT, ls="--", lw=1.4); ax.text(2.4, 0.0193, "exact", color=ACCENT, fontsize=9, ha="right")
for i,v in enumerate(rmses_r): ax.text(i, v+0.0004, f"{v:.4f}", ha="center", fontsize=9)
ax.set_xticks(range(3)); ax.set_xticklabels(names, fontsize=9)
ax.set_ylabel("blended RMSE"); ax.set_ylim(0.018, 0.036)
ax.set_title("IonQ runs — blended RMSE vs exact", weight="bold", loc="left", fontsize=11)
clean(ax); plt.savefig(f"{G}/g10_ionq_runs.png"); plt.close(); saved.append("g10_ionq_runs")

# ========== G11: window convergence (memory capacity) ==========
Ws = [2,4,8,12,18]; errs = [0.324, 0.0712, 0.0288, 0.0132, 8.2e-15]
fig, ax = plt.subplots(figsize=(4.2, 3.2))
ax.semilogy(Ws, errs, "o-", color=QUANTUM, lw=2.2, ms=8, mfc="white", mec=QUANTUM, mew=2, zorder=3)
ax.axvline(12, color=GOLD, ls=":", lw=1.5); ax.text(12.3, 1e-3, "W=12\n(used)", fontsize=8.5, color=INK)
ax.set_xlabel("memory window  $W$"); ax.set_ylabel("max feature error (log)")
ax.set_title("Memory capacity — finite window suffices", weight="bold", loc="left", fontsize=11)
clean(ax); plt.savefig(f"{G}/g11_window.png"); plt.close(); saved.append("g11_window")

print(f"wrote {len(saved)} gallery figures to figures/gallery/:")
for s in saved: print("  ", s)
