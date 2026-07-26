"""
Study 4 -- Reservoir-size scaling.

Re-runs the walk-forward forecast for reservoirs n = 6..12 using exact evolution
(Phase 2 reservoir, proven identical to the circuit), confirming and extending
the Phase 2 scaling trend under the executed pipeline. n = 14,16 exceed dense
density-matrix memory (4^n) and are run on qBraid with the Aer MPS backend via
study_scaling_mps.py; here we report 6..12 with per-size wall-clock.

Output: results/simulator/scaling.json
"""
import sys as _sys, os as _os  # artemis_qrc path shim
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "..", "src", "artemis_qrc"))
import os
import json, time
from pathlib import Path
import numpy as np
from pipeline import load_dataset, exact_features, walk_forward_forecast
from metrics import summarise

OUT = Path(os.path.join(os.path.dirname(__file__), "..", "..", "results", "simulator")); OUT.mkdir(exist_ok=True)
CONFIGS = {6: (3, 3), 8: (3, 5), 10: (3, 7), 12: (3, 9)}


def main(sizes=(6, 8, 10, 12), seeds=(42, 7)):
    ds = load_dataset(); y, min_train = ds["y"], ds["min_train"]; y_te = y[min_train:]
    out = {}
    for n in sizes:
        ni, nh = CONFIGS[n]; rmses, qlks = [], []; t0 = time.time()
        for s in seeds:
            feats = exact_features(ds["X"], n_input=ni, n_hidden=nh, tau=10.0, seed=s)
            m = summarise(y_te, walk_forward_forecast(feats, y, min_train), name=f"n{n}")
            rmses.append(m["RMSE"]); qlks.append(m["QLIKE"])
        out[f"n={n}"] = {"n_total": n, "RMSE_mean": float(np.mean(rmses)),
                         "RMSE_std": float(np.std(rmses)), "QLIKE_mean": float(np.mean(qlks)),
                         "wall_s": time.time() - t0, "protocol": "exact walk-forward"}
        json.dump(out, open(OUT / "scaling.json", "w"), indent=2)
        r = out[f"n={n}"]
        print(f"n={n:2d}: RMSE={r['RMSE_mean']:.5f}+/-{r['RMSE_std']:.5f} "
              f"QLIKE={r['QLIKE_mean']:.4f} | {r['wall_s']:.0f}s")
    print("wrote results/simulator/scaling.json")


if __name__ == "__main__":
    import sys
    sizes = tuple(int(x) for x in sys.argv[1].split(",")) if len(sys.argv) > 1 else (6, 8, 10, 12)
    main(sizes=sizes)
