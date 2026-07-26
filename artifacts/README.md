# Circuit artifacts

All current artifacts are for **QR1** (single reservoir: tau=10, seed=42, no-reset).
QR2 (the ensemble headline: tau=10 seed 42 + tau=5 seed 43, features averaged) has
not yet been run on hardware; QR2 folders are placeholders (`PENDING.md`) to be
filled once those runs land.

## Layout

```
artifacts/
├── qasm/
│   ├── logical/
│   │   ├── qr1/   <- 8 device-agnostic QR1 circuits (from make_artifacts.py)
│   │   └── qr2/   <- PENDING (ensemble circuits)
│   └── ibm_transpiled/   <- IBM heavy-hex-routed QASM (make_artifacts.py --ibm)
├── circuit_diagrams/
│   ├── qr1/   <- QR1 circuit + depth-series diagrams
│   └── (qr2 to follow)
└── ibm_runs/
    ├── qr1/   <- REAL IBM Quantum Platform records for QR1 (runs 1/3/5)
    └── qr2/   <- PENDING (ensemble hardware runs)
```

## QR1 logical circuits (`qasm/logical/qr1/`, `circuit_diagrams/qr1/`)

A circuit is defined by (Trotter steps `p`, memory window `W`); shots/repeats reuse
the same circuit, so the QR1 study reduces to **8 distinct designs**, all regenerable
from source via `experiments/make_artifacts.py`.

| Circuit | logical depth | Used in |
|---------|--------------|---------|
| `reservoir_p1_w2` | 27 | single point; forecast; shot study; depth p=1; repeatability |
| `reservoir_p2_w2` | 47 | depth study p=2 |
| `reservoir_p3_w2` | 67 | depth study p=3 |
| `reservoir_p4_w2` | 87 | depth study p=4 |
| `reservoir_p5_w2` | 107 | depth study p=5 |
| `reservoir_p1_w3` | 38 | window study W=3 |
| `reservoir_p1_w4` | 49 | window study W=4 |
| `reservoir_p1_w5` | 60 | window study W=5 |

## QR1 real IBM execution records (`ibm_runs/qr1/`)

Official IBM Quantum Platform artifacts, downloaded from the console — the
authoritative record that these jobs ran on `ibm_marrakesh`:

- `run1/`, `run3/`, `run5/` — one folder per hardware run
- each `job-<id>/` has: `circuit-<id>.svg` (the REAL fully-transpiled circuit as
  executed on the heavy-hex lattice), `job-<id>-info.json` (backend, cost,
  timestamps), `job-<id>-result.json` (returned data)
- `run5/session-*/` — batch session record + `session-*-jobs.csv`
- `JOB_INDEX.csv` — all 12 real jobs

The logical QASM shows the circuit our code defines; the IBM records are IBM's own
receipt that we ran it.
