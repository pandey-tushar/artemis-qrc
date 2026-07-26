"""
Oxford-Man robustness check.

The brief suggests the Oxford-Man Realized Volatility dataset as a data source.
Our primary results use S&P 500 daily-close RV; here we re-run the QRC pipeline
on the Oxford-Man .SPX 5-minute realized-variance series to confirm the findings
transfer to the suggested, higher-quality data source. Same reservoir, same
readout, same walk-forward protocol; only the input RV series changes.

Output: ../../results/benchmarks/oxford_man_robustness.json
"""
from __future__ import annotations
import sys as _sys, os as _os  # artemis_qrc path shim
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "..", "src", "artemis_qrc"))
import os, json
from pathlib import Path
import numpy as np
import pandas as pd

from qrc import QRCConfig, QuantumReservoir
from readout import PolynomialRidgeReadout
from metrics import summarise
from pipeline import walk_forward_windows

OUT = Path(os.path.join(os.path.dirname(__file__), "..", "..", "results", "benchmarks")); OUT.mkdir(exist_ok=True)


def load_oxford_monthly(path=None, symbol=".SPX"):
    if path is None:
        import os
        here=os.path.dirname(__file__)
        for c in [os.path.join(here,"..","..","data","oxford_man_rv.csv"),"oxford_man_rv.csv"]:
            if os.path.exists(c): path=c; break
    """Monthly realized volatility from Oxford-Man 5-min realized variance (rv5)."""
    df = pd.read_csv(path)
    df = df[df["Symbol"] == symbol].copy()
    df["date"] = pd.to_datetime(df.iloc[:, 0], utc=True).dt.tz_localize(None)
    df = df.set_index("date").sort_index()
    daily_rv = np.sqrt(df["rv5"].clip(lower=0))          # daily realized vol
    monthly = daily_rv.groupby(pd.Grouper(freq="ME")).mean().dropna()
    return monthly


def build_features(rv, n_input=3):
    d = pd.DataFrame({"rv": rv})
    d["lag1"] = d["rv"].shift(1)
    d["mean3"] = d["rv"].shift(1).rolling(3).mean()
    d["mean12"] = d["rv"].shift(1).rolling(12).mean()
    cols = ["lag1", "mean3", "mean12"][:n_input]
    d = d.dropna(subset=["rv"] + cols)
    return d[cols].to_numpy(), d["rv"].to_numpy()


def normalise(Xtr, Xte):
    mn, mx = Xtr.min(0), Xtr.max(0)
    span = np.where(mx - mn > 1e-12, mx - mn, 1.0)
    return (Xtr - mn) / span, np.clip((Xte - mn) / span, 0, 1)


def main():
    rv = load_oxford_monthly()
    X, y = build_features(rv)
    n = len(y); n_test = int(np.ceil(0.30 * n)); mt = n - n_test
    Xtr, Xte = normalise(X[:mt], X[mt:]); Xn = np.vstack([Xtr, Xte])

    # QR2 ensemble features (same as primary pipeline)
    blocks = []
    for tau, seed in [(10.0, 42), (5.0, 43)]:
        blocks.append(QuantumReservoir(QRCConfig(3, 5, tau, seed=seed)).run(Xn))
    feats = np.concatenate(blocks, axis=1)

    preds = np.zeros(len(y) - mt)
    for i, (te, ti) in enumerate(walk_forward_windows(len(y), mt, 1)):
        head = PolynomialRidgeReadout(2, 1e-3).fit(feats[:te], y[:te])
        preds[i] = head.predict(feats[ti])[0]
    y_te = y[mt:]
    m = summarise(y_te, preds, "QR2-oxfordman")

    # persistence baseline on same series
    from metrics import rmse
    per = rmse(y_te, y[mt-1:-1])
    out = {"task": "oxford_man_robustness", "data_source": "oxford_man:.SPX rv5",
           "n_months": int(n), "n_test": int(n_test),
           "QR2": {"RMSE": m["RMSE"], "QLIKE": m["QLIKE"],
                   "MZ_slope": m["MZ"]["slope"], "MZ_r2": m["MZ"]["r2"]},
           "persistence_RMSE": float(per)}
    json.dump(out, open(OUT / "oxford_man_robustness.json", "w"), indent=2)
    print(f"Oxford-Man .SPX robustness ({n} months, {n_test} test):")
    print(f"  QR2: RMSE={m['RMSE']:.5f} QLIKE={m['QLIKE']:.4f} "
          f"MZslope={m['MZ']['slope']:.3f}")
    print(f"  persistence RMSE={per:.5f}")
    print("wrote ../../results/benchmarks/oxford_man_robustness.json")


if __name__ == "__main__":
    main()
