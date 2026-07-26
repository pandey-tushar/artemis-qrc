"""
Study 3 -- Hardware noise (depolarizing + amplitude damping).

Runs the Trotterized reservoir under a device-style noise model (rates in the
p = 1e-3 .. 1e-2 range) and reports the forecast vs the noiseless reference,
testing the Ahmed et al. (2025) prediction that mild dissipation can act as a
mild regulariser rather than simply degrading performance. Locally this uses an
Aer noise model; on qBraid the identical path uses IonQ's hardware noise model
(Backend('ionq_sim', ...) with ionq_noise='forte-1').

Output: results/simulator/noise.json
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


def noisy_features(ds, p1, p2, gamma, shots=8192, window=12, trotter=4, indices=None):
    X = ds["X"]
    res = CircuitReservoir(CircuitQRCConfig(n_input=3, n_hidden=5, tau=10.0, seed=42,
                                            window=window, trotter_steps=trotter))
    be = Backend("aer_noise", shots=shots, seed=0,
                 noise_kwargs=dict(p1=p1, p2=p2, gamma=gamma))
    rows = list(range(len(X))) if indices is None else list(indices)
    fb = be.features_batch([res.build_state_circuit(res.window_for(X, t)) for t in rows], res.n)
    feats = np.full((len(X), res.n), np.nan)
    for r, t in enumerate(rows):
        feats[t] = fb[r]
    return feats


def main(step=4, window=12, trotter=4):
    ds = load_dataset()
    X, y, min_train = ds["X"], ds["y"], ds["min_train"]
    y_te = y[min_train:]
    exact = exact_features(X, tau=10.0, seed=42)
    ref = summarise(y_te, walk_forward_forecast(exact, y, min_train), name="noiseless")
    out = {"noiseless": {"RMSE": ref["RMSE"], "QLIKE": ref["QLIKE"]}, "noise": {}}
    print(f"noiseless: RMSE={ref['RMSE']:.5f} QLIKE={ref['QLIKE']:.4f}")
    test_idx = list(range(min_train, len(X), step))
    # (p1 1q depol, p2 2q depol, gamma amp damping)
    levels = {"low": (1e-4, 1e-3, 1e-4), "mid": (1e-3, 5e-3, 1e-3), "high": (3e-3, 1e-2, 3e-3)}
    for name, (p1, p2, g) in levels.items():
        t0 = time.time()
        feats = exact.copy()
        nf = noisy_features(ds, p1, p2, g, window=window, trotter=trotter, indices=test_idx)
        for t in test_idx:
            feats[t] = nf[t]
        m = summarise(y_te, walk_forward_forecast(feats, y, min_train), name=name)
        out["noise"][name] = {"p1": p1, "p2": p2, "gamma": g, "RMSE": m["RMSE"],
                              "QLIKE": m["QLIKE"], "wall_s": time.time() - t0}
        print(f"  {name:4s} (p2={p2:.0e}): RMSE={m['RMSE']:.5f} QLIKE={m['QLIKE']:.4f} | {time.time()-t0:.0f}s")
    json.dump(out, open(OUT / "noise.json", "w"), indent=2)
    print("wrote results/simulator/noise.json")


if __name__ == "__main__":
    import sys
    main(step=int(sys.argv[1]) if len(sys.argv) > 1 else 4)
