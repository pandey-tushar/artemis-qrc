"""Circuit-reservoir faithfulness tests (heavier; needs qiskit)."""
import numpy as np
from qrc import QRCConfig, QuantumReservoir


def test_circuit_matches_exact_reservoir():
    """The circuit reservoir must reproduce the exact reservoir to ~machine precision."""
    from circuit_reservoir import CircuitQRCConfig, CircuitReservoir
    from backend import Backend
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (14, 3))
    ref = QuantumReservoir(QRCConfig(3, 5, 10.0, seed=42)).run(X)
    res = CircuitReservoir(CircuitQRCConfig(3, 5, 10.0, seed=42, window=14, trotter_steps=0))
    be = Backend("statevector")
    circ = be.features(res.build_state_circuit(res.window_for(X, len(X) - 1)), res.n)
    assert np.max(np.abs(circ - ref[-1])) < 1e-9
