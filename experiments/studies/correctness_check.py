"""
Correctness check: the Qiskit circuit reservoir reproduces the Phase 2
statevector reservoir (qrc.py) on which our validated Phase 2 results rest.

Verifies:
  (A) With exact (HamiltonianGate) evolution and a full window, the circuit's
      density-matrix <Z_i> features match the Phase 2 reservoir to machine
      precision -- confirming the circuit structure (reset-based memory, RY
      encoding, Z readout, qubit ordering, mixed-state handling) is faithful.
  (B) The bounded-window features converge to the full-history features as the
      window W grows, so the window is a controlled approximation governed by the
      reservoir's (already measured) fading memory, not an uncontrolled cut.
  (A') The data re-uploading path (k=2) is faithful too.

The exact/infinite-shot reference is the Phase 2 numpy reservoir itself -- proven
identical here, and reused (fast) as the noiseless reference in the studies.

Run:  python correctness_check.py
"""
from __future__ import annotations
import sys as _sys, os as _os  # artemis_qrc path shim
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "..", "src", "artemis_qrc"))

import numpy as np

from qrc import QRCConfig, QuantumReservoir
from circuit_reservoir import CircuitQRCConfig, CircuitReservoir
from backend import z_expectations_statevector


def circuit_features(X, window, reuploads=1, trotter_steps=0,
                     n_input=3, n_hidden=5, tau=10.0, seed=42):
    res = CircuitReservoir(CircuitQRCConfig(
        n_input=n_input, n_hidden=n_hidden, tau=tau, seed=seed,
        reuploads=reuploads, window=window, trotter_steps=trotter_steps))
    n = res.n
    return np.vstack([z_expectations_statevector(res.build_state_circuit(res.window_for(X, t)), n)
                      for t in range(len(X))])


def main():
    rng = np.random.default_rng(0)
    n_input, n_hidden, tau, seed = 3, 5, 10.0, 42
    T = 18
    X = rng.uniform(0.0, 1.0, size=(T, n_input))

    print("=" * 68)
    print("Correctness: circuit reservoir vs Phase 2 statevector reservoir")
    print(f"n={n_input+n_hidden}  n_input={n_input}  tau={tau}  T={T}")
    print("=" * 68)

    ref = QuantumReservoir(QRCConfig(n_input=n_input, n_hidden=n_hidden, tau=tau, seed=seed)).run(X)

    print("\n[B] Bounded-window convergence (max |feature error| vs full history):")
    for W in [2, 4, 8, 12, T]:
        err = np.max(np.abs(circuit_features(X, window=W) - ref))
        print(f"    W={W:3d} | max abs error = {err:.2e}")

    err_A = np.max(np.abs(circuit_features(X, window=T) - ref))
    print(f"\n[A]  Exact evolution, full window: max abs error = {err_A:.2e}  "
          f"{'PASS' if err_A < 1e-9 else 'FAIL'}")

    ref_ru = QuantumReservoir(QRCConfig(n_input=n_input, n_hidden=n_hidden, tau=tau,
                                        seed=seed, reuploads=2)).run(X)
    err_Ap = np.max(np.abs(circuit_features(X, window=T, reuploads=2) - ref_ru))
    print(f"[A'] Re-uploading (k=2), full window: max abs error = {err_Ap:.2e}  "
          f"{'PASS' if err_Ap < 1e-9 else 'FAIL'}")

    ok = err_A < 1e-9 and err_Ap < 1e-9
    print(f"\n{'ALL CHECKS PASS -- circuit reservoir is faithful to Phase 2.' if ok else 'FAILURE'}")
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if main() else 1)
