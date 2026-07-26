"""
Verify the hardware headline numbers without a QPU.

Loads the raw per-month <Z> expectation values that each device returned (committed in
results/hardware/), recomputes the feature gaps and the blended walk-forward RMSEs from
scratch, and checks them against the committed summaries. This is the same analysis code
used for every surface, so a reviewer can confirm the hardware rows of the README table
from the raw device output alone.

Runs on CPU in under a minute, no credentials.

    python experiments/verify_hardware.py
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "src", "artemis_qrc"))
import os, json
import numpy as np
from pipeline import (load_dataset, exact_features, exact_ensemble_features,
                      walk_forward_forecast)
from metrics import summarise

R = os.path.join(os.path.dirname(__file__), "..", "results")


def load(path):
    p = os.path.join(R, path)
    return json.load(open(p)) if os.path.exists(p) else None


def blended_rmse(hw_feats, exact, y, mt):
    """Swap the hardware months into the exact feature series and re-run the forecast."""
    mix = exact.copy()
    for t, v in hw_feats.items():
        mix[t] = v
    pred = walk_forward_forecast(mix, y, mt)
    return summarise(y[mt:], pred)["RMSE"]


def main():
    ds = load_dataset()
    X, y, mt = ds["X"], ds["y"], ds["min_train"]

    # exact references, computed live (seeded, bit-reproducible)
    ex1 = exact_features(X)
    ex2 = exact_ensemble_features(X)

    runs = [
        # (label, raw file, summary file + key, ensemble?)
        ("IonQ-sim QR1 deep   (t8/w12, 5000sh, 20mo)",
         "hardware/ionq/ionq_sim_run_np20_s5000_t8_w12.json",
         ("hardware/ionq/ionq_sim_run_np20_s5000_t8_w12_summary.json", "RMSE_with_hw_points"), False),
        ("IonQ-sim QR2 deep   (t8/w12, 5000sh, 20mo)",
         "hardware/ionq/ionq_sim_qr2_run_np20_s5000_t8_w12.json",
         ("hardware/ionq/ionq_sim_qr2_run_np20_s5000_t8_w12_summary.json", "RMSE_with_hw_points"), True),
        ("IonQ-sim QR1 shallow (t1/w2, 200sh, 12mo)",
         "hardware/ionq/ionq_sim_qr1_run_np12_s200_t1_w2.json",
         ("hardware/ionq/ionq_sim_qr1_run_np12_s200_t1_w2_summary.json", "RMSE_with_hw_points"), False),
        ("IonQ-sim QR2 shallow (t1/w2, 200sh, 12mo)",
         "hardware/ionq/ionq_sim_qr2_run_np12_s200_t1_w2.json",
         ("hardware/ionq/ionq_sim_qr2_run_np12_s200_t1_w2_summary.json", "RMSE_with_hw_points"), True),
        ("IBM QR2 shallow      (t1/w2, 200sh, 12mo)",
         "hardware/ibm/ibm_marrakesh_qr2_run_np12_s200_t1_w2.json",
         ("hardware/ibm/ibm_marrakesh_qr2_run_np12_s200_t1_w2_summary.json", "RMSE_with_hw_points"), True),
    ]

    print(f"{'run':44s} {'gap':>6s} {'RMSE (recomputed)':>18s} {'committed':>10s}  match")
    print("-" * 88)
    all_ok = True
    for label, raw_path, (summ_path, key), ens in runs:
        raw = load(raw_path)
        if raw is None:
            print(f"{label:44s}  raw file missing, skipped"); continue
        hw = {int(k): np.array(v) for k, v in raw["features"].items()}
        exact = ex2 if ens else ex1
        gap = float(np.mean([np.mean(np.abs(hw[t] - exact[t])) for t in hw]))
        rmse = blended_rmse(hw, exact, y, mt)
        committed = load(summ_path)
        cval = committed.get(key) if committed else None
        ok = cval is not None and abs(rmse - cval) < 5e-4
        all_ok &= ok
        print(f"{label:44s} {gap:6.3f} {rmse:18.5f} {cval:10.5f}  {'OK' if ok else 'MISMATCH'}")

    # IBM QR1 forecast: raw features live in the tiers file under t1:month:<idx> keys
    tiers = load("hardware/ibm/ibm_marrakesh_forecast_tiers_features.json")
    summ = load("hardware/ibm/ibm_marrakesh_forecast_tiers.json")
    if tiers and summ:
        hw = {int(k.split(":")[-1]): np.array(v) for k, v in tiers.items() if k.startswith("t1:")}
        gap = float(np.mean([np.mean(np.abs(hw[t] - ex1[t])) for t in hw]))
        rmse = blended_rmse(hw, ex1, y, mt)
        cval = summ["tier1_forecast"]["RMSE_hw_blended"]
        ok = abs(rmse - cval) < 5e-4
        all_ok &= ok
        print(f"{'IBM QR1 shallow      (t1/w2, 200sh, 12mo)':44s} {gap:6.3f} {rmse:18.5f} {cval:10.5f}  {'OK' if ok else 'MISMATCH'}")

    print("-" * 88)
    if all_ok:
        print("All hardware RMSEs recomputed from raw device output match the committed summaries.")
    else:
        print("MISMATCH found: a recomputed value differs from its committed summary.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
