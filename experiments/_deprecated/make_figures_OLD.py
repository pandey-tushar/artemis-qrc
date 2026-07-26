"""
Regenerate all publication figures with a cohesive visual design.

A single style block (palette, typography, spacing) is applied to every figure so
the set reads as one visual language. Run: python make_figures.py
Outputs PNGs to figures/.
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "src", "artemis_qrc"))
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
from matplotlib.ticker import MultipleLocator

# ------------------------- design system -------------------------
INK      = "#1a1a2e"     # near-black text
QUANTUM  = "#5b4cdb"     # primary (quantum / QRC)
QUANTUM2 = "#8b7ff0"     # light quantum
CLASSIC  = "#e07a5f"     # classical baseline (warm)
ACCENT   = "#3aafa9"     # teal accent
GOLD     = "#e9b44c"     # highlight
GREY     = "#9a9ab0"
GRID     = "#e6e6ef"
BG       = "#ffffff"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "font.size": 11,
    "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": "#c7c7d6", "axes.linewidth": 1.0,
    "xtick.color": INK, "ytick.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.9,
    "axes.axisbelow": True, "figure.dpi": 200, "savefig.dpi": 200,
    "savefig.bbox": "tight", "savefig.facecolor": BG, "figure.facecolor": BG,
    "axes.facecolor": BG,
})
FIG = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(FIG, exist_ok=True)


def _clean(ax, spines=("top", "right")):
    for s in spines:
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


def _tag(ax, text, color=QUANTUM):
    """A small finding label in the corner — turns a chart into a takeaway."""
    ax.text(0.98, 0.03, text, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=9.5, style="italic", color=color,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=color, lw=1, alpha=0.9))


from pipeline import (load_dataset, exact_features, exact_ensemble_features,
                      walk_forward_forecast)
ds = load_dataset(); X = ds["X"]; y = ds["y"]; mt = ds["min_train"]; idx = ds["idx"]
y_te = y[mt:]

# ============ FIG 1 — forecast overlay (the "it works" figure) ============
fq2 = exact_ensemble_features(X); pred = walk_forward_forecast(fq2, y, mt); d = idx[mt:]
fig, ax = plt.subplots(figsize=(7.2, 3.1))
# shade high-vol regimes softly
hi = np.percentile(y_te, 80)
ax.fill_between(d, 0, y_te.max()*1.1, where=y_te > hi, color=GOLD, alpha=0.10, lw=0)
ax.plot(d, y_te, color=INK, lw=2.0, label="Realised volatility", zorder=3)
ax.plot(d, pred, color=QUANTUM, lw=2.0, ls=(0, (4, 2)), label="QR2 forecast", zorder=4)
ax.fill_between(d, y_te, pred, color=QUANTUM, alpha=0.08, lw=0, zorder=2)
_clean(ax)
ax.set_ylim(0, y_te.max()*1.1); ax.margins(x=0.005)
ax.set_ylabel("monthly RV"); ax.set_title("Walk-forward volatility forecast — QR2 tracks calm and turbulent regimes",
                                           fontsize=11.5, weight="bold", loc="left", pad=8)
ax.legend(loc="upper right", frameon=False, fontsize=10, ncol=2)
plt.savefig(f"{FIG}/fig1_forecast.png"); plt.close()

# ============ FIG 2 — scaling (with predicted crossover) ============
ns = [6, 8, 10]; rm = [0.01865, 0.01821, 0.01718]; er = [0.00026, 0.00076, 0.00021]
fig, ax = plt.subplots(figsize=(3.7, 3.1))
# projection line to the classical level
xs = np.array([6, 16]); slope = (rm[2]-rm[0])/(10-6)
ax.plot(xs, rm[0] + slope*(xs-6), color=GREY, ls=":", lw=1.4, zorder=1)
ax.axhline(0.01740, color=CLASSIC, lw=1.6, ls="--", zorder=1)
ax.text(15.6, 0.01748, "HAR baseline", color=CLASSIC, fontsize=9, ha="right", va="bottom")
ax.errorbar(ns, rm, yerr=er, fmt="o-", color=QUANTUM, ecolor=QUANTUM2, elinewidth=2,
            capsize=4, lw=2.2, ms=8, mfc="white", mec=QUANTUM, mew=2, zorder=3)
ax.scatter([15], [rm[0]+slope*(15-6)], s=70, color=GOLD, edgecolor=INK, lw=1, zorder=4)
ax.annotate("projected\ncrossover", (15, rm[0]+slope*(15-6)), (12.5, 0.0170),
            fontsize=8.5, color=INK, ha="center",
            arrowprops=dict(arrowstyle="->", color=GREY, lw=1))
_clean(ax); ax.set_xticks([6, 8, 10, 12, 14, 16])
ax.set_xlabel("reservoir size  $n$"); ax.set_ylabel("walk-forward RMSE")
ax.set_title("Scaling", fontsize=11.5, weight="bold", loc="left")
plt.savefig(f"{FIG}/fig2_scaling.png"); plt.close()

# ============ FIG 3 — encoding density (dual metric) ============
ks = [1, 2, 3]; rm3 = [0.01897, 0.01786, 0.01777]; r2 = [0.116, 0.213, 0.194]
fig, ax = plt.subplots(figsize=(3.7, 3.1))
b1 = ax.bar([k-0.19 for k in ks], rm3, width=0.36, color=QUANTUM, label="RMSE", zorder=3)
ax2 = ax.twinx()
b2 = ax2.bar([k+0.19 for k in ks], r2, width=0.36, color=ACCENT, label="MZ $R^2$", zorder=3)
ax.set_ylim(0.0175, 0.0192); ax2.set_ylim(0, 0.28)
ax.set_xticks(ks); _clean(ax); _clean(ax2, spines=("top",))
ax.grid(False); ax2.grid(False)
ax.set_xlabel("re-uploading depth  $k$")
ax.set_ylabel("RMSE", color=QUANTUM); ax2.set_ylabel("MZ $R^2$", color=ACCENT)
ax.tick_params(axis="y", colors=QUANTUM); ax2.tick_params(axis="y", colors=ACCENT)
# star the sweet spot
ax.scatter([2], [0.01792], marker="*", s=260, color=GOLD, edgecolor=INK, lw=0.8, zorder=5, clip_on=False)
ax.set_title("Encoding density", fontsize=11.5, weight="bold", loc="left")
plt.savefig(f"{FIG}/fig3_encoding.png"); plt.close()

# ============ FIG 4 — shots convergence ============
sh = {256: 0.01925, 1024: 0.01900, 4096: 0.01982, 16384: 0.01894}; exact = 0.01897
fig, ax = plt.subplots(figsize=(3.7, 3.1))
ax.axhspan(exact-0.0002, exact+0.0002, color=ACCENT, alpha=0.12, lw=0)
ax.axhline(exact, color=ACCENT, lw=1.6, ls="--")
ax.text(300, exact+0.00022, "exact ($\\infty$ shots)", color=ACCENT, fontsize=9)
ax.plot(list(sh), list(sh.values()), "o-", color=QUANTUM, lw=2.2, ms=8,
        mfc="white", mec=QUANTUM, mew=2)
ax.set_xscale("log"); _clean(ax)
ax.set_xlabel("shots"); ax.set_ylabel("walk-forward RMSE")
ax.set_title("Shot budget", fontsize=11.5, weight="bold", loc="left")
plt.savefig(f"{FIG}/fig4_shots.png"); plt.close()

# ============ FIG 5 — IonQ error decomposition (horizontal, labelled) ============
fig, ax = plt.subplots(figsize=(4.0, 2.6))
ax.barh([0], [0.216], color=QUANTUM, zorder=3, height=0.55)
ax.barh([0], [0.062], left=[0.216], color=CLASSIC, zorder=3, height=0.55)
ax.text(0.216/2, 0, "Trotter  78%", ha="center", va="center", color="white",
        fontsize=11, weight="bold")
ax.text(0.216+0.062/2, 0, "shots\n22%", ha="center", va="center", color="white", fontsize=9.5)
ax.set_xlim(0, 0.30); ax.set_ylim(-0.5, 0.5); ax.set_yticks([])
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.tick_params(length=0)
ax.set_xlabel("mean feature error  $|\\Delta\\langle Z\\rangle|$")
ax.set_title("IonQ error budget — Trotter-dominated", fontsize=11.5, weight="bold", loc="left")
_tag(ax, "more shots won't help; lower $\\tau$", color=INK)
plt.savefig(f"{FIG}/fig5_decomp.png"); plt.close()

# ============ FIG 6 — IonQ per-month (uniformity) ============
ck = json.load(open(os.path.join(FIG, "..", "results", "hardware", "ionq", "ionq_sim_run_np20_s5000_t8_w12.json")))
feats = {int(k): np.array(v) for k, v in ck["features"].items()}
months = ck["meta"]["test_months"]; ex = exact_features(X); iidx = sorted(feats)
gaps = [np.mean(np.abs(feats[t]-ex[t])) for t in iidx]
fig, ax = plt.subplots(figsize=(7.2, 2.5))
bars = ax.bar(range(len(gaps)), gaps, color=QUANTUM2, edgecolor=QUANTUM, lw=0.8, zorder=3)
m = np.mean(gaps)
ax.axhline(m, color=CLASSIC, lw=1.8, ls="--", zorder=4)
ax.text(len(gaps)-0.5, m+0.006, f"mean {m:.3f}", color=CLASSIC, fontsize=9.5, ha="right", weight="bold")
_clean(ax)
ax.set_xticks(range(len(months))); ax.set_xticklabels([mm[:7] for mm in months], rotation=55, fontsize=7.5)
ax.set_ylabel("mean $|\\Delta\\langle Z\\rangle|$"); ax.set_ylim(0, max(gaps)*1.25)
ax.set_title("IonQ error is uniform across regimes (not spikes in turbulence)",
             fontsize=11.5, weight="bold", loc="left", pad=8)
plt.savefig(f"{FIG}/fig6_ionq_permonth.png"); plt.close()

print("wrote 6 polished figures to figures/")
