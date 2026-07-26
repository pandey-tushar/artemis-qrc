"""
Study 1 -- Trotter convergence (justifies the hardware circuit depth).

Exact evolution exp(-iH tau) is not directly executable on hardware; we Trotterize
it. This study shows how many Trotter steps are needed for the reservoir features
(and the downstream forecast) to converge to the exact reference, fixing the
Trotter depth used for the IonQ runs.

Output: results/simulator/trotter.json
"""
import sys as _sys, os as _os  # artemis_qrc path shim
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "..", "src", "artemis_qrc"))
import os
import json, time
from pathlib import Path
import numpy as np
from pipeline import (load_dataset, exact_features, walk_forward_forecast)
from circuit_reservoir import CircuitQRCConfig, CircuitReservoir
from backend import Backend
from metrics import summarise

OUT = Path(os.path.join(os.path.dirname(__file__), "..", "..", "results", "simulator")); OUT.mkdir(exist_ok=True)


def trotter_features(ds, steps, order=2, window=12, tau=10.0, seed=42, n_hidden=5, indices=None):
    X = ds["X"]
    res = CircuitReservoir(CircuitQRCConfig(n_input=3, n_hidden=n_hidden, tau=tau, seed=seed,
                                            window=window, trotter_steps=steps, trotter_order=order))
    be = Backend("statevector")   # exact readout of the (Trotterized) state, no shot noise
    rows = list(range(len(X))) if indices is None else list(indices)
    feats = np.full((len(X), res.n), np.nan)
    fb = be.features_batch([res.build_state_circuit(res.window_for(X, t)) for t in rows], res.n)
    for r, t in enumerate(rows):
        feats[t] = fb[r]
    return feats


def main(step=3, window=12):
    ds = load_dataset()
    X, y, min_train = ds["X"], ds["y"], ds["min_train"]
    y_te = y[min_train:]
    # exact reference (Phase 2 numpy)
    exact = exact_features(X, tau=10.0, seed=42)
    ref_pred = walk_forward_forecast(exact, y, min_train)
    ref = summarise(y_te, ref_pred, name="exact")
    out = {"exact": {"RMSE": ref["RMSE"], "QLIKE": ref["QLIKE"]}, "trotter": {}}
    print(f"exact QR1(tau=10): RMSE={ref['RMSE']:.5f}")
    # subsample test indices for speed; full run on qBraid uses step=1
    test_idx = list(range(min_train, len(X), step))
    for p in [1, 2, 4, 8]:
        t0 = time.time()
        feats = exact.copy()
        tf = trotter_features(ds, steps=p, window=window, indices=test_idx)
        for t in test_idx:
            feats[t] = tf[t]
        # forecast only on the subsampled test rows we recomputed
        sub_pred = walk_forward_forecast(feats, y, min_train)
        m = summarise(y_te, sub_pred, name=f"trotter{p}")
        # feature error vs exact on recomputed rows
        ferr = np.nanmax(np.abs(tf[test_idx] - exact[test_idx]))
        out["trotter"][p] = {"RMSE": m["RMSE"], "QLIKE": m["QLIKE"],
                             "max_feature_err": float(ferr), "wall_s": time.time() - t0}
        print(f"  Trotter steps={p}: RMSE={m['RMSE']:.5f} | max feat err={ferr:.3f} | {time.time()-t0:.0f}s")
    json.dump(out, open(OUT / "trotter.json", "w"), indent=2)
    print("wrote results/simulator/trotter.json")


if __name__ == "__main__":
    import sys
    step = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    main(step=step)
