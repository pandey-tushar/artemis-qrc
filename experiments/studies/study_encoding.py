"""
Study 5 -- Encoding density (data re-uploading depth k).

Sweeps re-uploading depth k = 1,2,3 (the QR-RU lever, never swept in Phase 2) at
fixed total evolution time tau, reporting forecast accuracy and calibration.
Uses exact evolution via the Phase 2 reservoir (proven identical to the circuit
in correctness_check.py); a representative point is re-verified on the circuit in
the notebook.

Output: results/simulator/encoding.json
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


def main():
    ds = load_dataset(); y, min_train = ds["y"], ds["min_train"]; y_te = y[min_train:]
    out = {}
    for k in [1, 2, 3]:
        t0 = time.time()
        feats = exact_features(ds["X"], tau=10.0, seed=42, reuploads=k)
        m = summarise(y_te, walk_forward_forecast(feats, y, min_train), name=f"k{k}")
        out[f"k={k}"] = {"reuploads": k, "RMSE": m["RMSE"], "QLIKE": m["QLIKE"],
                         "MZ_slope": m["MZ"]["slope"], "MZ_r2": m["MZ"]["r2"],
                         "wall_s": time.time() - t0}
        json.dump(out, open(OUT / "encoding.json", "w"), indent=2)
        print(f"k={k}: RMSE={m['RMSE']:.5f} QLIKE={m['QLIKE']:.4f} "
              f"MZslope={m['MZ']['slope']:.3f} R2={m['MZ']['r2']:.3f} | {time.time()-t0:.0f}s")
    print("wrote results/simulator/encoding.json")


if __name__ == "__main__":
    main()
