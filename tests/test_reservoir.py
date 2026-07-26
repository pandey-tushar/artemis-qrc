"""Unit tests for the Artemis QRC solution. Run: python -m pytest tests/ -q"""
import numpy as np
import pytest
from qrc import QRCConfig, QuantumReservoir
from pipeline import load_dataset, exact_features, exact_ensemble_features, walk_forward_forecast
from metrics import rmse, qlike, summarise
from readout import PolynomialRidgeReadout


def test_reservoir_output_shape():
    res = QuantumReservoir(QRCConfig(3, 5, 10.0, seed=42))
    X = np.random.default_rng(0).uniform(0, 1, (10, 3))
    F = res.run(X)
    assert F.shape == (10, 8)               # n_total = 3+5
    assert np.all(np.abs(F) <= 1.0 + 1e-9)  # <Z_i> in [-1,1]


def test_reservoir_deterministic():
    """Same seed + input -> identical features (reservoir is fixed)."""
    X = np.random.default_rng(1).uniform(0, 1, (8, 3))
    a = QuantumReservoir(QRCConfig(3, 5, 10.0, seed=42)).run(X)
    b = QuantumReservoir(QRCConfig(3, 5, 10.0, seed=42)).run(X)
    assert np.allclose(a, b)


def test_density_matrix_trace_preserved():
    res = QuantumReservoir(QRCConfig(3, 5, 10.0, seed=42))
    res.step(np.array([0.3, 0.6, 0.9]))
    assert abs(np.real(np.trace(res.rho)) - 1.0) < 1e-9


def test_dataset_split():
    ds = load_dataset()
    assert ds["min_train"] + ds["n_test"] == len(ds["y"])
    assert ds["n_test"] > 0 and ds["min_train"] > 0


def test_reproduces_phase2_headline():
    """QR2 ensemble must reproduce the reported headline RMSE."""
    ds = load_dataset()
    feats = exact_ensemble_features(ds["X"])
    preds = walk_forward_forecast(feats, ds["y"], ds["min_train"])
    m = summarise(ds["y"][ds["min_train"]:], preds)
    assert abs(m["RMSE"] - 0.01738) < 5e-4


def test_encoding_reupload_helps():
    """k=2 re-uploading should not be worse than k=1 (documented result)."""
    ds = load_dataset()
    r1 = summarise(ds["y"][ds["min_train"]:],
                   walk_forward_forecast(exact_features(ds["X"], reuploads=1), ds["y"], ds["min_train"]))
    r2 = summarise(ds["y"][ds["min_train"]:],
                   walk_forward_forecast(exact_features(ds["X"], reuploads=2), ds["y"], ds["min_train"]))
    assert r2["RMSE"] <= r1["RMSE"] + 1e-6


def test_metrics_sane():
    y = np.array([0.02, 0.03, 0.04, 0.05])
    assert rmse(y, y) == 0.0
    assert qlike(y, y) < 1e-6
    assert summarise(y, y)["MZ"]["slope"] == pytest.approx(1.0, abs=1e-6)


def test_readout_fits_line():
    F = np.linspace(0, 1, 20).reshape(-1, 1)
    y = 3 * F[:, 0] + 1
    head = PolynomialRidgeReadout(2, 1e-6).fit(F, y)
    assert np.allclose(head.predict(F), y, atol=0.05)
