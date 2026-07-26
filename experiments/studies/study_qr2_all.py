"""
QR2 (ensemble) versions of all five simulator design studies, for symmetry with
the QR1 studies (scaling, encoding, shots, noise, trotter).

QR2 = ensemble of two reservoirs (tau=10 seed42 + tau=5 seed43), features
concatenated. Each study mirrors its QR1 counterpart's protocol so the numbers
are directly comparable.

Note on 'scaling' for an ensemble: we scale BOTH members to size n (the ensemble
is two reservoirs of the same size). This answers "does a larger ensemble help?"
-- a slightly different question from single-reservoir scaling, reported honestly.

Outputs: results/simulator/qr2_<study>.json
Run: python study_qr2_all.py [study]   (study in scaling,encoding,shots,noise,trotter,all)
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "..", "src", "artemis_qrc"))
import os, json, time
from pathlib import Path
import numpy as np
from pipeline import (load_dataset, exact_ensemble_features, ensemble_circuit_features,
                      walk_forward_forecast)
from circuit_reservoir import CircuitQRCConfig, CircuitReservoir
from backend import Backend
from metrics import summarise

OUT = Path(os.path.join(os.path.dirname(__file__), "..", "..", "results", "simulator")); OUT.mkdir(exist_ok=True)
TAUS, SEEDS = (10.0, 5.0), (42, 43)


def study_scaling(sizes=(6, 8, 10, 12)):
    """Ensemble scaling: both members at size n. Exact evolution."""
    ds = load_dataset(); y, mt = ds["y"], ds["min_train"]; y_te = y[mt:]
    CONFIGS = {6: (3, 3), 8: (3, 5), 10: (3, 7), 12: (3, 9)}
    out = {}
    for n in sizes:
        ni, nh = CONFIGS[n]; t0 = time.time()
        # ensemble at this size: exact_ensemble_features with n_input/n_hidden
        feats = exact_ensemble_features(ds["X"], taus=TAUS, seeds=SEEDS, n_input=ni, n_hidden=nh)
        m = summarise(y_te, walk_forward_forecast(feats, y, mt), name=f"n{n}")
        out[f"n={n}"] = {"n_total": n, "RMSE_mean": m["RMSE"], "QLIKE_mean": m["QLIKE"],
                         "wall_s": time.time() - t0, "protocol": "exact ensemble walk-forward"}
        json.dump(out, open(OUT / "qr2_scaling.json", "w"), indent=2)
        print(f"  n={n:2d}: RMSE={m['RMSE']:.5f} QLIKE={m['QLIKE']:.4f} | {out[f'n={n}']['wall_s']:.0f}s")
    return out


def study_encoding(ks=(1, 2, 3)):
    """Ensemble encoding density (data re-uploading k on both members)."""
    ds = load_dataset(); y, mt = ds["y"], ds["min_train"]; y_te = y[mt:]
    out = {}
    for k in ks:
        t0 = time.time()
        feats = exact_ensemble_features(ds["X"], taus=TAUS, seeds=SEEDS, reuploads=k)
        m = summarise(y_te, walk_forward_forecast(feats, y, mt), name=f"k{k}")
        out[f"k={k}"] = {"reuploads": k, "RMSE": m["RMSE"], "QLIKE": m["QLIKE"], "wall_s": time.time() - t0}
        json.dump(out, open(OUT / "qr2_encoding.json", "w"), indent=2)
        print(f"  k={k}: RMSE={m['RMSE']:.5f} QLIKE={m['QLIKE']:.4f}")
    return out


def study_shots(step=3, window=12, trotter=4, shot_levels=(128, 256, 512, 1024, 2048, 4096)):
    """Ensemble shot-budget convergence (Aer)."""
    ds = load_dataset(); X, y, mt = ds["X"], ds["y"], ds["min_train"]; y_te = y[mt:]
    exact = exact_ensemble_features(X, taus=TAUS, seeds=SEEDS)
    ref = summarise(y_te, walk_forward_forecast(exact, y, mt), name="exact")
    out = {"exact": {"RMSE": ref["RMSE"], "QLIKE": ref["QLIKE"]}, "shots": {}}
    print(f"  exact: RMSE={ref['RMSE']:.5f}")
    test_idx = list(range(mt, len(X), step))
    for sh in shot_levels:
        t0 = time.time()
        be = Backend("aer_shots", shots=sh, seed=0)
        nf = ensemble_circuit_features(X, be, taus=TAUS, seeds=SEEDS, window=window,
                                       trotter_steps=trotter, indices=test_idx)
        feats = exact.copy()
        for t in test_idx: feats[t] = nf[t]
        m = summarise(y_te, walk_forward_forecast(feats, y, mt), name=f"s{sh}")
        out["shots"][str(sh)] = {"shots": sh, "RMSE": m["RMSE"], "QLIKE": m["QLIKE"], "wall_s": time.time() - t0}
        json.dump(out, open(OUT / "qr2_shots.json", "w"), indent=2)
        print(f"  shots={sh:5d}: RMSE={m['RMSE']:.5f}")
    return out


def study_noise(step=4, window=12, trotter=4):
    """Ensemble depolarizing-noise sweep (Aer). The key QR2 study."""
    ds = load_dataset(); X, y, mt = ds["X"], ds["y"], ds["min_train"]; y_te = y[mt:]
    exact = exact_ensemble_features(X, taus=TAUS, seeds=SEEDS)
    ref = summarise(y_te, walk_forward_forecast(exact, y, mt), name="noiseless")
    out = {"noiseless": {"RMSE": ref["RMSE"], "QLIKE": ref["QLIKE"]}, "noise": {}}
    print(f"  noiseless: RMSE={ref['RMSE']:.5f}")
    test_idx = list(range(mt, len(X), step))
    levels = {"low": (1e-4, 1e-3, 1e-4), "mid": (1e-3, 5e-3, 1e-3), "high": (3e-3, 1e-2, 3e-3)}
    for name, (p1, p2, g) in levels.items():
        t0 = time.time()
        be = Backend("aer_noise", shots=8192, seed=0, noise_kwargs=dict(p1=p1, p2=p2, gamma=g))
        nf = ensemble_circuit_features(X, be, taus=TAUS, seeds=SEEDS, window=window,
                                       trotter_steps=trotter, indices=test_idx)
        feats = exact.copy()
        for t in test_idx: feats[t] = nf[t]
        m = summarise(y_te, walk_forward_forecast(feats, y, mt), name=name)
        out["noise"][name] = {"p1": p1, "p2": p2, "gamma": g, "RMSE": m["RMSE"],
                              "QLIKE": m["QLIKE"], "wall_s": time.time() - t0}
        json.dump(out, open(OUT / "qr2_noise.json", "w"), indent=2)
        print(f"  {name:4s} (p2={p2:.0e}): RMSE={m['RMSE']:.5f}")
    return out


def study_trotter(step=3, window=12, trotter_levels=(1, 2, 4, 6, 8)):
    """Ensemble Trotter-step error sweep (Aer, high shots)."""
    ds = load_dataset(); X, y, mt = ds["X"], ds["y"], ds["min_train"]; y_te = y[mt:]
    exact = exact_ensemble_features(X, taus=TAUS, seeds=SEEDS)
    ref = summarise(y_te, walk_forward_forecast(exact, y, mt), name="exact")
    out = {"exact": {"RMSE": ref["RMSE"], "QLIKE": ref["QLIKE"]}, "trotter": {}}
    print(f"  exact: RMSE={ref['RMSE']:.5f}")
    test_idx = list(range(mt, len(X), step))
    for p in trotter_levels:
        t0 = time.time()
        be = Backend("aer_shots", shots=8192, seed=0)
        nf = ensemble_circuit_features(X, be, taus=TAUS, seeds=SEEDS, window=window,
                                       trotter_steps=p, indices=test_idx)
        feats = exact.copy()
        for t in test_idx: feats[t] = nf[t]
        m = summarise(y_te, walk_forward_forecast(feats, y, mt), name=f"p{p}")
        # mean feature gap vs exact
        gap = float(np.mean([np.mean(np.abs(nf[t] - exact[t])) for t in test_idx]))
        out["trotter"][str(p)] = {"trotter_steps": p, "RMSE": m["RMSE"], "QLIKE": m["QLIKE"],
                                  "mean_feature_gap": round(gap, 4), "wall_s": time.time() - t0}
        json.dump(out, open(OUT / "qr2_trotter.json", "w"), indent=2)
        print(f"  p={p}: RMSE={m['RMSE']:.5f} gap={gap:.4f}")
    return out


STUDIES = {"scaling": study_scaling, "encoding": study_encoding, "shots": study_shots,
           "noise": study_noise, "trotter": study_trotter}

if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    todo = STUDIES.keys() if which == "all" else [which]
    for s in todo:
        print(f"\n=== QR2 {s} ===")
        STUDIES[s]()
    print("\ndone -> results/simulator/qr2_*.json")
