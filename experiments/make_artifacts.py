"""
Generate concrete circuit artifacts (QASM + diagrams) for the hardware runs.

The reservoir circuit is defined entirely by (trotter_steps p, window W). Shots and
repeats reuse the same circuit, so the whole hardware study reduces to 8 distinct
circuit designs. This script regenerates all of them deterministically from the
reservoir code -- no hardware or network needed.

Outputs:
  artifacts/qasm/logical/         8 logical (device-agnostic) OpenQASM files
  artifacts/qasm/ibm_transpiled/  IBM heavy-hex-routed QASM (needs --ibm + creds)
  artifacts/circuit_diagrams/     PNG diagrams (canonical circuit, annotated, depth series)

Usage:
  python make_artifacts.py            # logical QASM + diagrams (offline, free)
  python make_artifacts.py --ibm      # also emit IBM-transpiled QASM (needs IBM creds)
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "src", "artemis_qrc"))
import os, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from circuit_reservoir import CircuitQRCConfig, CircuitReservoir
from pipeline import load_dataset
from qiskit import transpile
from qiskit.qasm2 import dumps as qasm2_dumps

ART = os.path.join(os.path.dirname(__file__), "..", "artifacts")
QL = os.path.join(ART, "qasm", "logical", "qr1")
QI = os.path.join(ART, "qasm", "ibm_transpiled")
DG = os.path.join(ART, "circuit_diagrams", "qr1")
for d in (QL, QI, DG):
    os.makedirs(d, exist_ok=True)

# the 8 distinct circuit designs used across ALL runs
DESIGNS = [(1, 2), (2, 2), (3, 2), (4, 2), (5, 2), (1, 3), (1, 4), (1, 5)]


def build(p, w):
    res = CircuitReservoir(CircuitQRCConfig(3, 5, 10.0, seed=42,
                                            window=w, trotter_steps=p, no_reset=True))
    ds = load_dataset()
    X = ds["X"]
    return res, res.build_state_circuit(res.window_for(X, len(X) - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ibm", action="store_true", help="also emit IBM-transpiled QASM (needs creds)")
    ap.add_argument("--backend", default="ibm_marrakesh")
    ap.add_argument("--channel", default="ibm_cloud")
    args = ap.parse_args()

    # ---- 1. logical QASM for all 8 designs ----
    print("Logical QASM (device-agnostic):")
    for p, w in DESIGNS:
        _, qc = build(p, w)
        path = os.path.join(QL, f"reservoir_p{p}_w{w}.qasm")
        open(path, "w").write(qasm2_dumps(qc))
        print(f"  reservoir_p{p}_w{w}.qasm  (logical depth {qc.depth()})")

    # ---- 2. diagrams ----
    print("\nCircuit diagrams:")
    # canonical circuit (p1_w2)
    _, qc = build(1, 2)
    fig = qc.draw(output="mpl", fold=-1)
    fig.suptitle("Artemis QRC reservoir circuit (p=1, W=2): the hardware-agnostic circuit",
                 fontsize=11, y=1.02)
    fig.savefig(os.path.join(DG, "reservoir_p1_w2.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  reservoir_p1_w2.png")

    # depth series p1/p3/p5 stacked
    fig, axes = plt.subplots(3, 1, figsize=(11, 9))
    for ax, p in zip(axes, (1, 3, 5)):
        _, qcp = build(p, 2)
        qcp.draw(output="mpl", ax=ax, fold=-1)
        ax.set_title(f"Trotter p={p}  (logical depth {qcp.depth()})", fontsize=10, loc="left")
    fig.suptitle("Reservoir circuit at increasing Trotter depth", fontsize=12)
    fig.savefig(os.path.join(DG, "depth_series_p1_p3_p5.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("  depth_series_p1_p3_p5.png")

    # ---- 3. IBM-transpiled QASM (optional) ----
    if args.ibm:
        print("\nIBM-transpiled QASM (heavy-hex routed):")
        from qiskit_ibm_runtime import QiskitRuntimeService
        service = QiskitRuntimeService(channel=args.channel)
        backend = service.backend(args.backend)
        for p, w in [(1, 2), (2, 2), (3, 2), (4, 2), (5, 2)]:  # the depth series
            _, qc = build(p, w)
            tqc = transpile(qc, backend=backend, optimization_level=3)
            path = os.path.join(QI, f"reservoir_p{p}_w{w}_{backend.name}.qasm")
            open(path, "w").write(qasm2_dumps(tqc))
            print(f"  reservoir_p{p}_w{w}_{backend.name}.qasm  (transpiled depth {tqc.depth()})")
        # transpiled diagram of the canonical one
        _, qc = build(1, 2)
        tqc = transpile(qc, backend=backend, optimization_level=3)
        fig = tqc.draw(output="mpl", fold=40)
        fig.suptitle(f"Same circuit transpiled for {backend.name} (depth {tqc.depth()}): SWAP overhead",
                     fontsize=11, y=1.01)
        fig.savefig(os.path.join(DG, "reservoir_ibm_transpiled.png"), dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"  reservoir_ibm_transpiled.png")
    else:
        print("\n(skipping IBM-transpiled QASM; pass --ibm with credentials to generate)")

    print(f"\nartifacts written under {os.path.normpath(ART)}/")


if __name__ == "__main__":
    main()
