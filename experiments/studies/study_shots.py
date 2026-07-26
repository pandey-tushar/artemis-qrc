"""
Study 2 -- Shot budget (finite-sampling of the reservoir readout).

Phase 2 used exact <Z_i>. On hardware each <Z_i> is estimated from a finite
number of shots. This study sweeps the shot budget and reports how the forecast
degrades, using EXACT reservoir evolution so the effect isolated is pure
measurement (shot) noise, not Trotter error. Runs on the exact-evolution circuit
sampled at each shot count (locally via Aer; identical code path on IonQ sim).

Output: results/simulator/shots.json
"""
import sys as _sys, os as _os  # artemis_qrc path shim
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "..", "src", "artemis_qrc"))
import os
import json, time
from pathlib import Path
import numpy as np
from pipeline import load_dataset, exact_features, walk_forward_forecast
from circuit_reservoir import CircuitQRCConfig, CircuitReservoir
from backend import Backend
from metrics import summarise

OUT = Path(os.path.join(os.path.dirname(__file__), "..", "..", "results", "simulator")); OUT.mkdir(exist_ok=True)


def sampled_features(ds, shots, window=12, tau=10.0, seed=42, n_hidden=5, indices=None, bseed=0):
    X = ds["X"]
    res = CircuitReservoir(CircuitQRCConfig(n_input=3, n_hidden=n_hidden, tau=tau, seed=seed,
                                            window=window, trotter_steps=0))  # exact evolution
    be = Backend("aer_shots", shots=shots, seed=bseed)
    rows = list(range(len(X))) if indices is None else list(indices)
    fb = be.features_batch([res.build_state_circuit(res.window_for(X, t)) for t in rows], res.n)
    feats = np.full((len(X), res.n), np.nan)
    for r, t in enumerate(rows):
        feats[t] = fb[r]
    return feats


def main(step=3, window=12):
    ds = load_dataset()
    X, y, min_train = ds["X"], ds["y"], ds["min_train"]
    y_te = y[min_train:]
    exact = exact_features(X, tau=10.0, seed=42)
    ref = summarise(y_te, walk_forward_forecast(exact, y, min_train), name="exact")
    out = {"exact_infinite_shots": {"RMSE": ref["RMSE"], "QLIKE": ref["QLIKE"]}, "shots": {}}
    print(f"exact (infinite shots): RMSE={ref['RMSE']:.5f} QLIKE={ref['QLIKE']:.4f}")
    test_idx = list(range(min_train, len(X), step))
    for shots in [256, 1024, 4096, 16384]:
        t0 = time.time()
        feats = exact.copy()
        sf = sampled_features(ds, shots, window=window, indices=test_idx)
        for t in test_idx:
            feats[t] = sf[t]
        m = summarise(y_te, walk_forward_forecast(feats, y, min_train), name=f"shots{shots}")
        out["shots"][shots] = {"RMSE": m["RMSE"], "QLIKE": m["QLIKE"], "wall_s": time.time() - t0}
        print(f"  shots={shots:6d}: RMSE={m['RMSE']:.5f} QLIKE={m['QLIKE']:.4f} | {time.time()-t0:.0f}s")
    json.dump(out, open(OUT / "shots.json", "w"), indent=2)
    print("wrote results/simulator/shots.json")


if __name__ == "__main__":
    import sys
    main(step=int(sys.argv[1]) if len(sys.argv) > 1 else 3)
