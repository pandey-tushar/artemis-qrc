"""
End-to-end reservoir probe on the IonQ simulator (run AFTER probe_ionq.py works).

Builds a small reservoir state circuit, computes <Z_i> three ways -- exact
reference, local Aer sampling, and the IonQ cloud simulator -- and compares them.
If the IonQ <Z_i> match the exact reference within shot noise, the full path
(submission, auto-measurement, bit-ordering, counts parsing) is correct. If some
qubits are consistently flipped or permuted, we have a bit-ordering mismatch to
fix in z_expectations_from_counts.

Costs a few small simulator jobs (free/cheap). No QPU.

Usage:  python probe_reservoir.py
"""
import sys as _sys, os as _os  # artemis_qrc path shim
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "..", "src", "artemis_qrc"))
import numpy as np
from pipeline import load_dataset
from circuit_reservoir import CircuitQRCConfig, CircuitReservoir
from backend import Backend

ds = load_dataset(); X = ds["X"]
# Ordering test needs DISTINCT <Z_i>, not real data. Use a synthetic single-step
# input with large, distinct feature values so any qubit reordering is obvious.
res = CircuitReservoir(CircuitQRCConfig(n_input=3, n_hidden=5, tau=10.0, seed=42,
                                        window=1, trotter_steps=16))
X_win = np.array([[0.9, 0.5, 0.1]])          # one timestep, distinct encodings
qc = res.build_state_circuit(X_win)
n = res.n

exact = Backend("statevector").features(qc, n)
aer   = Backend("aer_shots", shots=20000, seed=0).features(qc, n)
ionq  = Backend("ionq_sim",  shots=20000, seed=0).features(qc, n)

np.set_printoptions(precision=3, suppress=True)
print("exact <Z_i>:", exact)
print("aer   <Z_i>:", aer,  "| max|d|=%.3f" % np.max(np.abs(aer  - exact)))
print("ionq  <Z_i>:", ionq, "| max|d|=%.3f" % np.max(np.abs(ionq - exact)))

# ordering diagnostic: does reversing qubit order match better?
print("ionq vs exact       max|d| = %.3f" % np.max(np.abs(ionq - exact)))
print("ionq vs exact[::-1] max|d| = %.3f" % np.max(np.abs(ionq - exact[::-1])))
ok = np.max(np.abs(ionq - exact)) < 0.05   # 20k shots -> ~0.007 stderr, 0.05 is safe
print("\n%s: IonQ simulator reproduces exact <Z_i> within shot noise."
      % ("PASS" if ok else "CHECK ORDERING"))
if not ok:
    print("If 'ionq vs exact[::-1]' is small, bit order is reversed -> fix "
          "z_expectations_from_counts in backend.py.")
