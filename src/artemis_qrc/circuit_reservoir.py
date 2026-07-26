"""
Circuit-based Quantum Reservoir Computing (Phase 3).

This module re-expresses the Phase 2 quantum reservoir --- validated in
statevector form in qrc.py --- as an explicit Qiskit circuit that can be
executed on simulators and on real quantum hardware (IonQ trapped-ion via qBraid,
and IBM superconducting via Qiskit Runtime) -- the circuit is hardware-agnostic,
submitted unchanged to each backend after a standard gate decomposition. Through the qBraid
runtime. The physics is identical to Phase 2:

    H = sum_{i<j} J_ij X_i X_j + v sum_i Z_i,    J_ij ~ U(0,1) fixed,  v = 1
    per step:  reset input qubits -> RY(pi * x_i) encode -> evolve exp(-i H tau)
    readout:   <Z_i> on all n qubits

Two design points let the same code run in exact simulation, in shot-based
simulation, under a hardware noise model, and on the QPU:

1.  Reset-based memory.  In Phase 2 the input register is traced out and reset
    to |0> each step; on a circuit this is exactly a `reset` instruction on the
    input qubits.  The hidden qubits are never measured mid-sequence, so their
    memory is preserved --- matching Phase 2 exactly.

2.  Bounded memory window (W).  Reading <Z_i> at time t requires terminal
    measurement, which collapses the state, so each timestep needs its own
    circuit.  A circuit that replays the whole history from t=0 would grow
    without bound.  Instead we replay only the last W inputs.  This is justified
    directly by the Phase 2 measurement that the reservoir's memory decays over a
    few lags (integrated timescale ~13 months, dominated by the first few); with
    W well beyond that horizon the bounded-window features match full-history
    features to numerical precision, while circuit depth stays O(W) independent
    of t.  We verify this in correctness_check.py.

Evolution can be exact (HamiltonianGate, for the correctness check and noiseless
reference) or Trotterized (PauliEvolutionGate, for hardware, where an arbitrary
n-qubit unitary is not directly executable).  study_trotter.py shows the Trotter
depth needed for convergence.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import HamiltonianGate
from qiskit.quantum_info import SparsePauliOp

from qrc import (random_ising_hamiltonian, single_qubit_op, two_qubit_op,
                 X as _X, Z as _Z, QRCConfig, QuantumReservoir)
import scipy.linalg as _sla


def trotter_unitary(n: int, J: np.ndarray, v: float, tau: float,
                    reps: int, order: int = 2) -> np.ndarray:
    """
    Dense 2^n x 2^n Trotter approximation of exp(-i H tau) for
        H = sum_{i<j} J_ij X_i X_j + v sum_i Z_i,
    built from the same single/two-qubit term exponentials the circuit uses
    (RZ(2 v dt) = exp(-i v dt Z), RXX(2 J dt) = exp(-i J dt XX)). Used for the
    fast numpy Trotter reservoir on the simulator side; the Aer circuit produces
    the identical map (verified in study_trotter.py).
    """
    dt = tau / reps
    D = 2 ** n
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if J[i, j] != 0.0]

    def field(scale):
        M = np.eye(D, dtype=complex)
        for i in range(n):
            M = _sla.expm(-1j * v * dt * scale * single_qubit_op(_Z, i, n)) @ M
        return M

    def coupling(scale):
        M = np.eye(D, dtype=complex)
        for (i, j) in pairs:
            M = _sla.expm(-1j * J[i, j] * dt * scale * two_qubit_op(_X, i, _X, j, n)) @ M
        return M

    if order == 1:
        slice_U = coupling(1.0) @ field(1.0)
    else:
        f = field(0.5)
        slice_U = f @ coupling(1.0) @ f
    U = np.linalg.matrix_power(slice_U, reps)
    return U


def trotter_reservoir(cfg) -> QuantumReservoir:
    """
    A Phase 2 QuantumReservoir whose evolution unitary is the Trotter unitary
    instead of the exact one. Reuses all Phase 2 step/partial-trace/readout logic
    (fast), so the 'infinite-shot Trotter reservoir' features are cheap to compute
    for the full series.
    """
    qcfg = QRCConfig(n_input=cfg.n_input, n_hidden=cfg.n_hidden, tau=cfg.tau,
                     v=cfg.v, j_max=cfg.j_max, seed=cfg.seed, reuploads=cfg.reuploads)
    res = QuantumReservoir(qcfg)
    if cfg.trotter_steps and cfg.trotter_steps > 0:
        U = trotter_unitary(res.n, res.J, cfg.v, cfg.tau, cfg.trotter_steps, cfg.trotter_order)
        res.U, res.U_dag = U, U.conj().T
        if res.reuploads > 1:
            Us = trotter_unitary(res.n, res.J, cfg.v, cfg.tau / res.reuploads,
                                 max(1, cfg.trotter_steps // res.reuploads), cfg.trotter_order)
            res.U_sub, res.U_sub_dag = Us, Us.conj().T
    return res


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class CircuitQRCConfig:
    n_input: int
    n_hidden: int
    tau: float
    v: float = 1.0
    j_max: float = 1.0
    seed: int = 42
    reuploads: int = 1          # data re-uploading depth within a timestep
    window: int = 24            # bounded memory window W (timesteps replayed)
    no_reset: bool = False      # hardware-compatible: skip mid-circuit reset (most QPUs, incl. IonQ & IBM open devices, lack it)
    trotter_steps: int = 0      # 0 => exact HamiltonianGate; >0 => Trotter reps
    trotter_order: int = 2      # 1 = Lie, 2 = 2nd-order Suzuki

    @property
    def n_total(self) -> int:
        return self.n_input + self.n_hidden


# ---------------------------------------------------------------------------
# Hamiltonian as a Qiskit operator (matches qrc.random_ising_hamiltonian)
# ---------------------------------------------------------------------------

def ising_sparse_pauli(n: int, v: float, seed: int, j_max: float) -> SparsePauliOp:
    """
    Build H = sum_{i<j} J_ij X_i X_j + v sum_i Z_i as a SparsePauliOp using the
    SAME seeded J-matrix as the Phase 2 numpy reservoir, so the two agree exactly.

    Qubit-order convention: qrc.py treats qubit 0 as the leftmost tensor factor.
    Qiskit's Pauli label strings are little-endian (rightmost char = qubit 0), so
    we build label strings indexed from the right to match qrc.py qubit indices.
    """
    _, J = random_ising_hamiltonian(n, v, seed, j_max)  # identical J to Phase 2
    terms: list[tuple[str, complex]] = []

    def label(active: dict[int, str]) -> str:
        # Consistent little-endian: qubit i sits at string index (n-1-i), the same
        # convention used by the Z-readout and by Qiskit gate/qubit indexing. The
        # physics (and every <Z_i>) matches the big-endian Phase 2 reservoir
        # because the J-matrix pairing and per-qubit roles are preserved; only the
        # amplitude indexing differs, which is unobservable.
        chars = ["I"] * n
        for q, p in active.items():
            chars[n - 1 - q] = p
        return "".join(chars)

    for i in range(n):
        for j in range(i + 1, n):
            if J[i, j] != 0.0:
                terms.append((label({i: "X", j: "X"}), J[i, j]))
    for i in range(n):
        terms.append((label({i: "Z"}), v))

    return SparsePauliOp.from_list(terms, num_qubits=n)


# ---------------------------------------------------------------------------
# Circuit builder
# ---------------------------------------------------------------------------

class CircuitReservoir:
    """
    Build the Qiskit circuit that produces the reservoir state at a chosen time
    step, replaying a bounded window of recent inputs. Terminal measurement is
    added by the caller (statevector reads Z exactly; shot/QPU reads from counts).
    """

    def __init__(self, cfg: CircuitQRCConfig):
        self.cfg = cfg
        self.n = cfg.n_total
        self.H = ising_sparse_pauli(self.n, cfg.v, cfg.seed, cfg.j_max)
        _, self.J = random_ising_hamiltonian(self.n, cfg.v, cfg.seed, cfg.j_max)
        self.v = cfg.v
        self.reuploads = max(1, cfg.reuploads)

        # Pre-build the evolution gate(s). For re-uploading we evolve tau/k per
        # sub-step so total evolution per timestep stays tau (matches Phase 2).
        self._evo_full = self._evolution_gate(cfg.tau)
        if self.reuploads > 1:
            self._evo_sub = self._evolution_gate(cfg.tau / self.reuploads)

    def _evolution_gate(self, t: float):
        if self.cfg.trotter_steps <= 0:
            # Exact evolution (correctness check / noiseless reference).
            return ("exact", HamiltonianGate(self.H.to_matrix(), time=t))
        # Explicit-gate Trotter, built from native RXX/RZ (no synthesis at
        # transpile time; RXX/RZ decompose to the standard basis every backend accepts).
        return ("trotter", self._trotter_circuit(t, self.cfg.trotter_steps,
                                                 self.cfg.trotter_order))

    def _trotter_circuit(self, t: float, reps: int, order: int) -> QuantumCircuit:
        """
        Trotter approximation of exp(-i H t) for
            H = sum_{i<j} J_ij X_i X_j + v sum_i Z_i,
        as an explicit RXX/RZ circuit.

        Qiskit conventions: RZ(a) = exp(-i a/2 Z), RXX(a) = exp(-i a/2 X⊗X).
        So a single coupling term exp(-i J_ij t X_i X_j) is RXX(2 J_ij t), and
        the field term exp(-i v t Z_i) is RZ(2 v t). We split t into `reps`
        Trotter slices; order=2 uses the symmetric (Strang) splitting.
        """
        qc = QuantumCircuit(self.n, name=f"U(t={t:.3g})")
        dt = t / reps
        n = self.n
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if self.J[i, j] != 0.0]

        def field(scale):
            for i in range(n):
                qc.rz(2.0 * self.v * dt * scale, i)

        def coupling(scale):
            for (i, j) in pairs:
                qc.rxx(2.0 * self.J[i, j] * dt * scale, i, j)

        for _ in range(reps):
            if order == 1:
                field(1.0)
                coupling(1.0)
            else:  # 2nd-order symmetric: field/2, coupling, field/2
                field(0.5)
                coupling(1.0)
                field(0.5)
        return qc

    def _append_evolution(self, qc: QuantumCircuit, evo) -> None:
        kind, obj = evo
        if kind == "exact":
            qc.append(obj, range(self.n))
        else:
            qc.compose(obj, range(self.n), inplace=True)

    def _apply_step(self, qc: QuantumCircuit, x: np.ndarray, first: bool) -> None:
        """One reservoir timestep: (reset inputs) -> encode -> evolve."""
        n_in = self.cfg.n_input
        if not first and not self.cfg.no_reset:
            for q in range(n_in):          # trace-out + |0> reset of input register
                qc.reset(q)
        if self.reuploads == 1:
            for i in range(n_in):
                qc.ry(np.pi * float(x[i]), i)
            self._append_evolution(qc, self._evo_full)
        else:
            for _ in range(self.reuploads):  # data re-uploading
                for i in range(n_in):
                    qc.ry(np.pi * float(x[i]), i)
                self._append_evolution(qc, self._evo_sub)

    def build_state_circuit(self, X_window: np.ndarray) -> QuantumCircuit:
        """
        Circuit that prepares the reservoir state after replaying the inputs in
        X_window (shape (m, n_input), oldest first). No measurement appended.
        """
        qc = QuantumCircuit(self.n)
        for t, x in enumerate(X_window):
            self._apply_step(qc, x, first=(t == 0))
        return qc

    def window_for(self, X: np.ndarray, t: int) -> np.ndarray:
        """Bounded window of inputs ending at time t (inclusive)."""
        lo = max(0, t - self.cfg.window + 1)
        return X[lo:t + 1]
