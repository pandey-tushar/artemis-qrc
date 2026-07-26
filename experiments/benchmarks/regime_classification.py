"""
Volatility-regime classification (second evaluation angle).

The brief frames the task as volatility *regime detection*. Beyond RV regression
(RMSE/QLIKE), we cast the same walk-forward forecasts as a binary regime
classifier: a month is "high-volatility" if its RV exceeds a training-set
quantile. We threshold the QRC's forecast at the same quantile and report
accuracy / macro-F1, against (i) a HAR-logistic classifier on the same features
and (ii) the majority-class floor, on the identical chronological split.

This reuses the volatility forecasts from pipeline.py; nothing about the
reservoir changes. Output: results/benchmarks/regime_classification.json
"""
from __future__ import annotations
import sys as _sys, os as _os  # artemis_qrc path shim
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "..", "src", "artemis_qrc"))
import os, json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

from pipeline import (load_dataset, exact_ensemble_features, exact_features,
                      walk_forward_forecast, walk_forward_windows)

OUT = Path(os.path.join(os.path.dirname(__file__), "..", "..", "results", "benchmarks")); OUT.mkdir(exist_ok=True)


def regime_labels(y, train_end, quantile=0.67):
    """High-vol (1) if RV exceeds the TRAIN-set quantile; frozen threshold (no leakage)."""
    thr = np.quantile(y[:train_end], quantile)
    return (y > thr).astype(int), thr


def main(quantile=0.67):
    ds = load_dataset(); y = ds["y"]; X = ds["X"]; mt = ds["min_train"]
    labels, thr = regime_labels(y, mt, quantile)
    y_te = y[mt:]; lab_te = labels[mt:]

    # QRC regression -> threshold into regime at the same train quantile
    fq2 = exact_ensemble_features(X)
    qrc_pred = walk_forward_forecast(fq2, y, mt)
    qrc_regime = (qrc_pred > thr).astype(int)
    qrc_acc = accuracy_score(lab_te, qrc_regime)
    qrc_f1 = f1_score(lab_te, qrc_regime, zero_division=0)

    # HAR-logistic classifier on the same HAR features, walk-forward
    har_pred = np.zeros(len(y_te))
    for i, (te, ti) in enumerate(walk_forward_windows(len(y), mt, 1)):
        clf = LogisticRegression(max_iter=1000).fit(
            StandardScaler().fit_transform(X[:te]), labels[:te])
        sc = StandardScaler().fit(X[:te])
        har_pred[i] = clf.predict(sc.transform(X[ti]))[0]
    har_acc = accuracy_score(lab_te, har_pred)
    har_f1 = f1_score(lab_te, har_pred, zero_division=0)

    # majority-class floor
    floor = max(lab_te.mean(), 1 - lab_te.mean())

    out = {"task": "volatility_regime_classification", "quantile": quantile,
           "threshold": float(thr), "n_test": int(len(y_te)),
           "accuracy": {"qrc": float(qrc_acc), "har_logistic": float(har_acc),
                        "majority_floor": float(floor)},
           "macro_f1": {"qrc": float(qrc_f1), "har_logistic": float(har_f1)}}
    json.dump(out, open(OUT / "regime_classification.json", "w"), indent=2)
    print(f"Regime classification (q={quantile}, threshold={thr:.4f}):")
    print(f"  QRC:          acc={qrc_acc:.3f}  F1={qrc_f1:.3f}")
    print(f"  HAR-logistic: acc={har_acc:.3f}  F1={har_f1:.3f}")
    print(f"  majority floor: {floor:.3f}")
    print("wrote results/benchmarks/regime_classification.json")


if __name__ == "__main__":
    main()
