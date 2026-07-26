"""
Execution backends and <Z_i> readout for the circuit reservoir.

The reservoir compiles to a standard gate-model circuit (RY/RZ/RXX -> RX/RY/RZ/CX),
so it is HARDWARE-AGNOSTIC: the same circuit runs on a statevector simulator, a
shot-based simulator, a cloud trapped-ion backend, or a superconducting QPU. This
module provides the local + qBraid execution targets behind one name-selected
interface, so the studies never hard-code a backend:

    "statevector"       exact, noiseless (Aer) -- correctness + noiseless reference
    "aer_shots"         finite-shot sampling (Aer)   -- shot-budget study
    "aer_noise:<model>" Aer with a noise model       -- noise study (local proxy)
    "ionq_sim"          qBraid cloud simulator       -- on-platform noiseless run
    "ionq_qpu"          qBraid QPU (device set by QBRAID_QPU_ID) -- QPU execution

Backend NAMES retain the "ionq" prefix for backward compatibility with earlier
runs, but the qBraid QPU target is device-agnostic: QBRAID_QPU_ID selects the
device (IonQ Forte, IonQ via OpenQuantum, etc.). IBM superconducting hardware is
reached through a separate path (experiments/hardware/run_ibm.py, which uses
Qiskit Runtime directly) because IBM is not billed through qBraid credits; the
circuit submitted is identical.

The qBraid backends are constructed lazily and read the credential from the
environment (never from code): the qBraid runtime picks up the key configured in
qBraid Lab. No key is ever passed in source. If qbraid / a cloud credential is
unavailable (e.g. this sandbox), only the Aer backends work, which is all the
correctness check needs.

<Z_i> readout:
  - statevector: exact expectation from the Statevector object (infinite shots).
  - counts:      <Z_i> = (N(bit_i=0) - N(bit_i=1)) / N_shots, per qubit, from the
                 measurement histogram. Bit-order is normalised to qubit 0 = the
                 qrc.py convention.
"""
from __future__ import annotations

import os
from typing import Iterable

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector, DensityMatrix, SparsePauliOp
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, amplitude_damping_error


# ---------------------------------------------------------------------------
# Exact <Z_i> from a statevector (no sampling) -- the noiseless reference
# ---------------------------------------------------------------------------

def z_expectations_statevector(qc: QuantumCircuit, n: int) -> np.ndarray:
    """
    Exact <Z_i> for every qubit i, from the circuit's DENSITY MATRIX.

    The reservoir resets (traces out) the input register each step, so the state
    is generally mixed; a pure Statevector cannot represent it and would be
    incorrect. DensityMatrix handles `reset` as a channel. On hardware the same
    channel is realised physically and reproduced in expectation over shots.
    """
    rho = DensityMatrix(qc)
    out = np.empty(n)
    for i in range(n):
        label = ["I"] * n
        label[n - 1 - i] = "Z"          # qubit i -> position (n-1-i) in the string
        out[i] = np.real(rho.expectation_value(SparsePauliOp("".join(label))))
    return out


# ---------------------------------------------------------------------------
# <Z_i> from a measurement histogram (shots / hardware)
# ---------------------------------------------------------------------------

def z_expectations_from_counts(counts: dict[str, int], n: int) -> np.ndarray:
    """
    <Z_i> = (#bit_i=0 - #bit_i=1) / N. Qiskit bitstrings are little-endian
    (rightmost char = qubit 0), matching the qrc.py convention.
    """
    total = sum(counts.values())
    out = np.zeros(n)
    for bitstring, c in counts.items():
        bits = bitstring.replace(" ", "")
        for i in range(n):
            bit = int(bits[-(i + 1)])   # qubit i = i-th char from the right
            out[i] += c * (1.0 - 2.0 * bit)
    return out / total


def sample_shot_noise(z_exact: np.ndarray, shots: int, rng: np.random.Generator) -> np.ndarray:
    """
    Add finite-sampling noise to exact <Z_i> values.

    Each <Z_i> is read from the marginal of qubit i: P(bit_i=0) = (1 + <Z_i>)/2.
    From N joint shots the count of bit_i=0 is Binomial(N, p), so the estimator
    <Z_i>_hat = 2 * Binomial(N, p) / N - 1 exactly reproduces the per-qubit shot
    statistics of a real measurement. This is used for the full-series shot study;
    study_shots.py cross-checks it against Aer circuit sampling.
    """
    p = np.clip((1.0 + z_exact) / 2.0, 0.0, 1.0)
    counts = rng.binomial(shots, p)
    return 2.0 * counts / shots - 1.0


# ---------------------------------------------------------------------------
# Local Aer noise model (depolarizing + amplitude damping) for the noise study
# ---------------------------------------------------------------------------

def build_noise_model(p1: float = 1e-3, p2: float = 1e-2, gamma: float = 1e-3) -> NoiseModel:
    """
    Simple hardware-style noise: depolarizing on 1q/2q gates (p1/p2) and
    amplitude damping (gamma) on 1q gates. Rates match the p=1e-3..1e-2 range
    cited in the paper. For the on-platform study we additionally use IonQ's own
    hardware noise models via qBraid (backend "ionq_sim" with noise=...).
    """
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(p1, 1).compose(
        amplitude_damping_error(gamma)), ["ry", "rz", "rx", "h", "u"])
    nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2),
                                   ["rxx", "rzz", "cx", "cz", "rzx"])
    return nm


# ---------------------------------------------------------------------------
# Backend wrapper
# ---------------------------------------------------------------------------

class Backend:
    """
    Uniform feature readout across execution targets. All measured backends share
    one fast, faithful path: build the reservoir density matrix ONCE (Aer
    density-matrix method, with a noise model for aer_noise), then either read
    exact <Z_i> (shots<=0 / statevector) or sample `shots` bitstrings from its
    diagonal --- exactly what a real measurement does, without Aer re-simulating
    the reset-containing circuit per shot. qBraid backends do real sampling.
    """

    def __init__(self, name: str = "statevector", shots: int = 1024, seed: int = 0,
                 noise_kwargs: dict | None = None):
        self.name = name
        self.shots = shots
        self.seed = seed
        self.noise_kwargs = noise_kwargs or {}
        self._device = None
        self._aer = None

    # -- Aer density-matrix simulator (noise model for aer_noise) ----------
    def _aer_dm(self):
        if self._aer is None:
            if self.name.startswith("aer_noise"):
                self._aer = AerSimulator(method="density_matrix",
                                         noise_model=build_noise_model(**self.noise_kwargs))
            else:
                self._aer = AerSimulator(method="density_matrix")
        return self._aer

    def _diag(self, state_circuit: QuantumCircuit) -> np.ndarray:
        """Basis-outcome probabilities from the (possibly noisy) density matrix."""
        aer = self._aer_dm()
        qc = state_circuit.copy()
        qc.save_density_matrix()
        rho = aer.run(transpile(qc, aer, optimization_level=0)).result().data(0)["density_matrix"]
        diag = np.clip(np.real(np.diag(np.asarray(rho))), 0.0, None)
        s = diag.sum()
        return diag / s if s > 0 else diag

    def _sample_counts(self, diag: np.ndarray, n: int, seed_offset: int = 0) -> dict:
        rng = np.random.default_rng(self.seed + seed_offset)
        draws = rng.multinomial(self.shots, diag)
        return {format(k, f"0{n}b"): int(c) for k, c in enumerate(draws) if c > 0}

    # -- qBraid device (lazy; credential from qBraid Lab / environment only) ---
    # Device IDs are the qBraid QRNs shown by `qbraid devices list`. Defaults point
    # at IonQ; override with QBRAID_SIM_ID / QBRAID_QPU_ID to target any qBraid
    # device (e.g. openquantum:ionq:qpu:forte-1). IBM is reached via run_ibm.py.
    # env vars if the platform lists different IDs.
    IONQ_SIM_ID = "ionq:ionq:sim:simulator"
    IONQ_QPU_ID = "ionq:ionq:qpu:forte-1"

    def _qbraid_device(self):
        if self._device is None:
            import os
            from qbraid.runtime import QbraidProvider   # unified runtime, uses qBraid credits
            provider = QbraidProvider()                 # credential auto-configured on qBraid Lab
            if self.name == "ionq_sim":
                dev = os.environ.get("QBRAID_SIM_ID", self.IONQ_SIM_ID)
            else:
                dev = os.environ.get("QBRAID_QPU_ID", self.IONQ_QPU_ID)
            self._device = provider.get_device(dev)
        return self._device

    # -- single circuit ----------------------------------------------------
    def features(self, state_circuit: QuantumCircuit, n: int,
                 ionq_noise: str | None = None) -> np.ndarray:
        if self.name == "statevector":
            return z_expectations_statevector(state_circuit, n)
        if self.name.startswith("aer"):
            diag = self._diag(state_circuit)
            if self.shots is None or self.shots <= 0:
                # exact <Z_i> from the diagonal (no sampling)
                idx = np.arange(len(diag))
                out = np.zeros(n)
                for i in range(n):
                    bit = (idx >> (n - 1 - i)) & 1
                    out[i] = np.sum(diag * (1.0 - 2.0 * bit))
                return out
            return z_expectations_from_counts(self._sample_counts(diag, n), n)
        # qBraid: do NOT add measurement gates -- qBraid's IonQ-style conversion
        # ignores explicit `measure` and auto-measures all qubits at the end.
        # Adding measure_all() triggers a warning and can reorder the returned
        # bitstrings, corrupting the <Z_i> readout. Submit the bare state circuit.
        device = self._qbraid_device()
        # Decompose to a primitive basis so no custom gate definitions (RXX, named
        # composite U-blocks) reach the provider's QASM parser -- IonQ/OpenQuantum
        # and IBM all accept only standard gates. rz/rx/ry/cx are universal, so the
        # same decomposed circuit runs on every backend.
        qc = transpile(state_circuit, basis_gates=["rx", "ry", "rz", "cx"],
                       optimization_level=1)
        kw = {"shots": self.shots}
        if ionq_noise:
            kw["noise"] = {"model": ionq_noise}
        counts = device.run(qc, **kw).result().data.get_counts()
        return z_expectations_from_counts(counts, n)

    # -- batch -------------------------------------------------------------
    def features_batch(self, circuits: list[QuantumCircuit], n: int,
                       ionq_noise: str | None = None) -> np.ndarray:
        if self.name.startswith("aer") or self.name == "statevector":
            return np.vstack([self.features(c, n) for c in circuits])
        # qBraid batch submission. device.run(list) may return a list of jobs
        # (not one job), and per-version the result shape varies. Submit each
        # circuit individually and collect its counts -- robust across versions,
        # and fine for the modest point counts we run on the cloud/QPU.
        device = self._qbraid_device()
        kw = {"shots": self.shots}
        if ionq_noise:
            kw["noise"] = {"model": ionq_noise}
        feats = []
        for c in circuits:
            cc = transpile(c, basis_gates=["rx", "ry", "rz", "cx"], optimization_level=1)
            counts = device.run(cc, **kw).result().data.get_counts()
            feats.append(z_expectations_from_counts(counts, n))
        return np.vstack(feats)
