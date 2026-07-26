"""
Shared forecasting pipeline for all Phase 3 studies.

Turns a reservoir feature matrix -- however produced (exact numpy reference,
finite-shot circuits, noisy circuits, or any hardware backend: cloud trapped-ion
or superconducting QPU) -- into
walk-forward one-month-ahead realised-volatility forecast metrics, reusing the
validated Phase 2 readout, baselines and metrics unchanged. Because the
evaluation is identical across conditions, metric differences are attributable
solely to the condition (shots, noise, size, encoding).

Feature-computation scope (both supported):
  scope="full" : reservoir features for the WHOLE series recomputed under the
                 condition. Most rigorous, heavier. (option a)
  scope="test" : training rows use the exact reference (Phase 2 numpy, proven
                 identical to the circuit); only TEST rows are recomputed under
                 the condition. Faster; isolates the condition's out-of-sample
                 effect. (option b, default)
"""
from __future__ import annotations

import numpy as np

from data import prepare_dataset, walk_forward_windows
from metrics import summarise, diebold_mariano
from qrc import QRCConfig, QuantumReservoir
from readout import PolynomialRidgeReadout

READOUT_DEG, READOUT_ALPHA = 2, 1e-3
DATA_CFG = dict(csv_path=None, n_input=3, test_frac=0.30, start="1990-01-01")


def load_dataset(**overrides):
    cfg = {**DATA_CFG, **overrides}
    ds = prepare_dataset(**cfg)
    X = np.vstack([ds["X_train_norm"], ds["X_test_norm"]])
    return {"X": X, "y": ds["y_all"], "idx": ds["idx_all"],
            "min_train": ds["n_train"], "n_test": len(ds["y_all"]) - ds["n_train"]}


def exact_features(X, n_input=3, n_hidden=5, tau=10.0, seed=42, reuploads=1):
    cfg = QRCConfig(n_input=n_input, n_hidden=n_hidden, tau=tau, seed=seed, reuploads=reuploads)
    return QuantumReservoir(cfg).run(X)


def exact_ensemble_features(X, taus=(10.0, 5.0), seeds=(42, 43),
                            n_input=3, n_hidden=5, reuploads=1):
    blocks = [exact_features(X, n_input, n_hidden, t, s, reuploads) for t, s in zip(taus, seeds)]
    return np.concatenate(blocks, axis=1)


def circuit_features(X, backend, n_input=3, n_hidden=5, tau=10.0, seed=42,
                     reuploads=1, window=16, trotter_steps=4, trotter_order=2,
                     ionq_noise=None, indices=None):
    from circuit_reservoir import CircuitQRCConfig, CircuitReservoir
    cfg = CircuitQRCConfig(n_input=n_input, n_hidden=n_hidden, tau=tau, seed=seed,
                           reuploads=reuploads, window=window,
                           trotter_steps=trotter_steps, trotter_order=trotter_order)
    res = CircuitReservoir(cfg)
    n = res.n
    T = len(X)
    rows = list(range(T)) if indices is None else list(indices)
    circuits = [res.build_state_circuit(res.window_for(X, t)) for t in rows]
    feats_rows = backend.features_batch(circuits, n, ionq_noise=ionq_noise)
    out = np.full((T, n), np.nan)
    for r, t in enumerate(rows):
        out[t] = feats_rows[r]
    return out


def ensemble_circuit_features(X, backend, taus=(10.0, 5.0), seeds=(42, 43),
                              n_input=3, n_hidden=5, reuploads=1, window=16,
                              trotter_steps=4, ionq_noise=None, indices=None):
    blocks = [circuit_features(X, backend, n_input, n_hidden, t, s, reuploads,
                               window, trotter_steps, ionq_noise=ionq_noise, indices=indices)
              for t, s in zip(taus, seeds)]
    return np.concatenate(blocks, axis=1)


def walk_forward_forecast(feats_all, y_all, min_train, degree=READOUT_DEG, alpha=READOUT_ALPHA):
    preds = np.zeros(len(y_all) - min_train)
    for i, (t_end, test_idx) in enumerate(walk_forward_windows(len(y_all), min_train, 1)):
        head = PolynomialRidgeReadout(degree=degree, alpha=alpha).fit(feats_all[:t_end], y_all[:t_end])
        preds[i] = head.predict(feats_all[test_idx])[0]
    return preds


def run_forecast(feats_all, ds, name="model"):
    preds = walk_forward_forecast(feats_all, ds["y"], ds["min_train"])
    y_te = ds["y"][ds["min_train"]:]
    return preds, summarise(y_te, preds, name=name)


def features_under_condition(ds, backend, scope="test", ensemble=True,
                             reuploads=1, window=16, trotter_steps=4, ionq_noise=None,
                             taus=(10.0, 5.0), seeds=(42, 43)):
    X = ds["X"]
    exact = (exact_ensemble_features(X, taus=taus, seeds=seeds, reuploads=reuploads)
             if ensemble else exact_features(X, tau=taus[0], seed=seeds[0], reuploads=reuploads))
    if backend is None or backend.name == "statevector":
        return exact
    def feat_fn(idx):
        if ensemble:
            return ensemble_circuit_features(X, backend, taus=taus, seeds=seeds,
                                             reuploads=reuploads, window=window,
                                             trotter_steps=trotter_steps, ionq_noise=ionq_noise, indices=idx)
        return circuit_features(X, backend, tau=taus[0], seed=seeds[0], reuploads=reuploads,
                                window=window, trotter_steps=trotter_steps, ionq_noise=ionq_noise, indices=idx)
    if scope == "full":
        return feat_fn(None)
    test_rows = list(range(ds["min_train"], len(X)))
    cond = feat_fn(test_rows)
    out = exact.copy()
    out[test_rows] = cond[test_rows]
    return out
