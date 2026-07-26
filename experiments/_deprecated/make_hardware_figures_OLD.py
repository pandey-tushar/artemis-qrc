"""
Hardware-result figures from the IBM ibm_marrakesh runs.

Reads the canonical hardware results and produces publication figures with proper
titles, axis labels, legends, and error bars. Also builds the cross-data
comparative figures (simulator vs IonQ vs IBM). Same visual design as the other
figure scripts.

Run: python make_hardware_figures.py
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
HW = os.path.join(os.path.dirname(__file__), "..", "figures", "hardware")
os.makedirs(HW, exist_ok=True)

study = json.load(open(os.path.join(R, "hardware", "ibm", "ibm_marrakesh_study_ABCD_canonical.json")))
forecast = json.load(open(os.path.join(R, "hardware", "ibm", "ibm_marrakesh_forecast_tiers.json")))

def clean(ax, sp=("top", "right")):
    for s in sp: ax.spines[s].set_visible(False)
    ax.tick_params(length=0)

saved = []

# ===== H1: shot ladder with error bars + device-noise floor =====
b = study["B_shots"]
sh = [r["shots"] for r in b]; mean = [r["mean"] for r in b]; std = [r["std"] for r in b]
fig, ax = plt.subplots(figsize=(5.4, 3.4))
ax.errorbar(sh, mean, yerr=std, fmt="o-", color=QUANTUM, ecolor=QUANTUM2, elinewidth=2,
            capsize=4, lw=2.2, ms=8, mfc="white", mec=QUANTUM, mew=2, zorder=3)
floor = np.mean(mean[-2:])
ax.axhline(floor, color=CLASSIC, ls="--", lw=1.5)
ax.text(sh[-1], floor + 0.003, f"device-noise floor ~{floor:.3f}", color=CLASSIC,
        fontsize=9.5, ha="right", va="bottom")
ax.set_xscale("log"); clean(ax)
ax.set_xlabel("shots"); ax.set_ylabel(r"feature gap vs exact  $|\Delta\langle Z\rangle|$")
ax.set_title("IBM hardware: shot noise falls to a device-noise floor",
             fontsize=11.5, weight="bold", loc="left", pad=8)
plt.savefig(f"{HW}/hw_shot_ladder.png"); plt.close(); saved.append("hw_shot_ladder")

# ===== H2: depth study with error bars (honest: non-monotonic) =====
a = study["A_depth"]
d = [r["transpiled_depth"] for r in a]; am = [r["mean"] for r in a]; astd = [r["std"] for r in a]
pv = [r["trotter_p"] for r in a]
fig, ax = plt.subplots(figsize=(5.4, 3.4))
ax.errorbar(d, am, yerr=astd, fmt="s", color=QUANTUM, ecolor=QUANTUM2, elinewidth=2,
            capsize=4, ms=9, mfc="white", mec=QUANTUM, mew=2, zorder=3)
for x, y, p in zip(d, am, pv):
    ax.annotate(f"p={p}", (x, y), (x, y + max(astd) * 1.3), fontsize=8.5, ha="center", color=GREY)
# repeatability band for reference
rep = study["D_repeatability"]
ax.axhspan(rep["mean"] - rep["std"], rep["mean"] + rep["std"], color=GREY, alpha=0.12, lw=0)
ax.text(d[-1], rep["mean"], "  run-to-run\n  variability band", fontsize=8, color=GREY, va="center")
clean(ax)
ax.set_xlabel("transpiled circuit depth (heavy-hex routed)")
ax.set_ylabel(r"feature gap vs exact  $|\Delta\langle Z\rangle|$")
ax.set_title("IBM hardware: depth vs error — variability limits a clean trend",
             fontsize=11, weight="bold", loc="left", pad=8)
plt.savefig(f"{HW}/hw_depth.png"); plt.close(); saved.append("hw_depth")

# ===== H3: window sweep =====
c = study["C_window"]
wv = [r["window"] for r in c]; wm = [r["mean"] for r in c]; wstd = [r["std"] for r in c]
fig, ax = plt.subplots(figsize=(4.6, 3.4))
ax.errorbar(wv, wm, yerr=wstd, fmt="o-", color=ACCENT, ecolor="#8fd4cf", elinewidth=2,
            capsize=4, lw=2.2, ms=8, mfc="white", mec=ACCENT, mew=2, zorder=3)
ax.set_xticks(wv); clean(ax)
ax.set_xlabel("memory window  $W$"); ax.set_ylabel(r"feature gap  $|\Delta\langle Z\rangle|$")
ax.set_title("IBM hardware: window tolerated to W=4, cliff at W=5",
             fontsize=10.5, weight="bold", loc="left", pad=8)
plt.savefig(f"{HW}/hw_window.png"); plt.close(); saved.append("hw_window")

# ===== H4: reproducibility strip (10-15 identical runs) =====
rep = study["D_repeatability"]
vals = rep["all"]
fig, ax = plt.subplots(figsize=(4.6, 3.4))
x = np.random.default_rng(0).normal(1, 0.03, len(vals))
ax.scatter(x, vals, s=70, color=QUANTUM, alpha=0.7, edgecolor=INK, lw=0.6, zorder=3)
ax.axhline(rep["mean"], color=CLASSIC, lw=1.8, ls="--")
ax.axhspan(rep["mean"] - rep["std"], rep["mean"] + rep["std"], color=CLASSIC, alpha=0.10, lw=0)
ax.text(1.28, rep["mean"], f"mean {rep['mean']:.3f}\n±{rep['std']:.3f} ({100*rep['std']/rep['mean']:.0f}%)",
        fontsize=9, va="center", color=CLASSIC)
ax.set_xlim(0.6, 1.7); ax.set_xticks([]); clean(ax, sp=("top", "right", "bottom"))
ax.set_ylabel(r"feature gap  $|\Delta\langle Z\rangle|$")
ax.set_title(f"Reproducibility: identical circuit run {len(vals)}x",
             fontsize=11, weight="bold", loc="left", pad=8)
plt.savefig(f"{HW}/hw_reproducibility.png"); plt.close(); saved.append("hw_reproducibility")

# ===== H5: forecast comparison (exact vs IBM-blended vs classical) =====
t1 = forecast["tier1_forecast"]
fig, ax = plt.subplots(figsize=(5.6, 3.4))
labels = ["Exact\nreservoir", "IBM-hardware\nblended (12mo)", "HAR\n(classical)", "Persistence"]
vals = [t1["RMSE_exact"], t1["RMSE_hw_blended"], 0.01740, 0.01942]
cols = [ACCENT, QUANTUM, CLASSIC, GREY]
ax.bar(range(4), vals, color=cols, zorder=3, width=0.62)
for i, v in enumerate(vals):
    ax.text(i, v + 0.0004, f"{v:.4f}", ha="center", fontsize=9)
ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("walk-forward RMSE"); clean(ax)
ax.set_title("Forecast RMSE: hardware cost vs exact and classical",
             fontsize=11, weight="bold", loc="left", pad=8)
plt.savefig(f"{HW}/cmp_forecast.png"); plt.close(); saved.append("cmp_forecast")

# ===== H6: execution-surface comparison (error by surface) =====
# same-month feature gap across surfaces: exact(0) / IonQ-sim / IBM-hardware
fig, ax = plt.subplots(figsize=(5.2, 3.4))
surfaces = ["Exact\n(noiseless)", "IonQ sim\n(Trotter+shots)", "IBM hardware\n(+device noise)"]
# IonQ sim gap ~0.20 (deep circuit); IBM shallow shot-floor ~0.05; exact 0
gaps = [0.0, 0.20, np.mean([r["mean"] for r in study["B_shots"][-2:]])]
cols = [ACCENT, QUANTUM2, QUANTUM]
ax.bar(range(3), gaps, color=cols, zorder=3, width=0.6)
for i, v in enumerate(gaps):
    ax.text(i, v + 0.005, f"{v:.3f}" if v > 0 else "0 (ref)", ha="center", fontsize=9)
ax.set_xticks(range(3)); ax.set_xticklabels(surfaces, fontsize=9)
ax.set_ylabel(r"feature gap vs exact  $|\Delta\langle Z\rangle|$"); clean(ax)
ax.set_title("Error by execution surface (note: different circuit depths)",
             fontsize=10.5, weight="bold", loc="left", pad=8)
ax.text(0.98, 0.95, "IonQ: deep p=8 (d~4080)\nIBM: shallow p=1 (d~400)",
        transform=ax.transAxes, ha="right", va="top", fontsize=8, style="italic", color=GREY)
plt.savefig(f"{HW}/cmp_surfaces.png"); plt.close(); saved.append("cmp_surfaces")

print(f"wrote {len(saved)} hardware figures to figures/hardware/:")
for s in saved: print("  ", s)
