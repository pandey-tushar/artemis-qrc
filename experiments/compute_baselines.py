"""
Compute the classical baselines and the exact-reservoir headline, and write them to
results/baselines/baselines.json (the single source of truth the figures read).

Methodology matches the paper: the ESN uses the SAME polynomial-ridge readout and
walk-forward evaluation as the quantum reservoir (a matched-readout comparison), so
the only difference between ESN-8 and the reservoir is the feature map. HAR is the
standard OLS on the HAR features; persistence carries the last observation forward.

Runs on CPU in a few seconds, no credentials.

    python experiments/compute_baselines.py
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "src", "artemis_qrc"))
import os, json
import numpy as np
from pathlib import Path
from pipeline import (load_dataset, exact_features, exact_ensemble_features,
                      walk_forward_forecast, walk_forward_windows)
from metrics import summarise

OUT = Path(os.path.join(os.path.dirname(__file__), "..", "results", "baselines"))
OUT.mkdir(parents=True, exist_ok=True)


def esn_features(X, n_units=8, seed=0, spectral_radius=0.9, leak=1.0):
    """Classical echo-state reservoir features, read out by the same ridge as QRC."""
    rng = np.random.default_rng(seed); d = X.shape[1]
    Win = rng.uniform(-0.5, 0.5, size=(n_units, d))
    W = rng.uniform(-0.5, 0.5, size=(n_units, n_units))
    W *= spectral_radius / max(abs(np.linalg.eigvals(W)))
    s = np.zeros(n_units); out = np.zeros((len(X), n_units))
    for t, x in enumerate(X):
        s = (1 - leak) * s + leak * np.tanh(Win @ x + W @ s); out[t] = s
    return out


def har_ols(X, y, mt):
    """HAR via ordinary least squares, walk-forward."""
    preds = np.zeros(len(y) - mt)
    for i, (te, ti) in enumerate(walk_forward_windows(len(y), mt, 1)):
        A = np.hstack([np.ones((te, 1)), X[:te]])
        coef, _, _, _ = np.linalg.lstsq(A, y[:te], rcond=None)
        preds[i] = np.hstack([[1], X[ti[0]]]) @ coef
    return preds


def main():
    ds = load_dataset()
    X, y, mt = ds["X"], ds["y"], ds["min_train"]
    y_te = y[mt:]

    # exact reservoir headline (seeded, bit-reproducible)
    qr1 = summarise(y_te, walk_forward_forecast(exact_features(X), y, mt), name="QR1")
    qr2 = summarise(y_te, walk_forward_forecast(exact_ensemble_features(X), y, mt), name="QR2")

    # ESN-8 with the SAME polynomial-ridge readout as the quantum reservoir (matched readout)
    esn = summarise(y_te, walk_forward_forecast(esn_features(X, n_units=8, seed=0), y, mt), name="ESN-8")

    # HAR (OLS) and persistence
    har = summarise(y_te, har_ols(X, y, mt), name="HAR")
    per = summarise(y_te, y[mt-1:-1], name="Persistence")   # forecast = last observation

    out = {
        "_note": "Classical baselines and statevector-exact reservoir, 101-month test set. "
                 "ESN uses the same polynomial-ridge readout as QRC (matched-readout comparison).",
        "statevector_deep": {
            "QR1": {"RMSE": round(qr1["RMSE"], 5), "QLIKE": round(qr1["QLIKE"], 4)},
            "QR2": {"RMSE": round(qr2["RMSE"], 5), "QLIKE": round(qr2["QLIKE"], 4)},
        },
        "classical": {
            "HAR":         {"RMSE": round(har["RMSE"], 5), "QLIKE": round(har["QLIKE"], 4),
                            "MZ_slope": round(har["MZ"]["slope"], 3), "MZ_R2": round(har["MZ"]["r2"], 3)},
            "ESN-8":       {"RMSE": round(esn["RMSE"], 5), "QLIKE": round(esn["QLIKE"], 4),
                            "MZ_slope": round(esn["MZ"]["slope"], 3), "MZ_R2": round(esn["MZ"]["r2"], 3)},
            "Persistence": {"RMSE": round(per["RMSE"], 5), "QLIKE": round(per["QLIKE"], 4),
                            "MZ_slope": round(per["MZ"]["slope"], 3), "MZ_R2": round(per["MZ"]["r2"], 3)},
        },
        "quantum_calibration": {
            "QR2": {"MZ_slope": round(qr2["MZ"]["slope"], 3), "MZ_R2": round(qr2["MZ"]["r2"], 3)},
            "QR1": {"MZ_slope": round(qr1["MZ"]["slope"], 3), "MZ_R2": round(qr1["MZ"]["r2"], 3)},
        },
    }
    json.dump(out, open(OUT / "baselines.json", "w"), indent=2)

    print("Classical baselines and exact headline (101-month test set, matched readout):")
    print(f"  QR2 (ensemble):  RMSE {qr2['RMSE']:.5f}")
    print(f"  QR1 (single):    RMSE {qr1['RMSE']:.5f}")
    print(f"  HAR:             RMSE {har['RMSE']:.5f}")
    print(f"  ESN-8:           RMSE {esn['RMSE']:.5f}")
    print(f"  Persistence:     RMSE {per['RMSE']:.5f}")
    print(f"\nwrote {OUT / 'baselines.json'}")


if __name__ == "__main__":
    main()
