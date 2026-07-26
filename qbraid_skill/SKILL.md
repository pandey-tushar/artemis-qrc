---
name: artemis-qrc-volatility
description: Configure, run, and reproduce the Team Artemis GIC 2026 Phase 3 quantum reservoir computing system for one-month-ahead realised-volatility forecasting of the S&P 500, end to end on qBraid Lab. Use when an agent must install the package, verify the circuit reservoir against the exact density-matrix reference, regenerate the headline walk-forward table, re-derive every hardware RMSE from raw device output, run the simulator studies and benchmarks, rebuild the figures, or submit IonQ and IBM jobs. Every step is one copy-paste command from the repository root and writes a self-contained JSON under results/.
license: MIT
compatibility: Runs on qBraid Lab or any machine with Python >= 3.10. The verification and simulation steps need only the packages in requirements.txt (numpy, scipy, pandas, scikit-learn, qiskit, matplotlib) and no credentials. IonQ steps additionally need qBraid credentials, which qBraid Lab provides automatically. IBM steps need a saved IBM Quantum account.
metadata:
  team: Artemis
  track: GIC 2026 qBraid / MITRE / JonesTrading, Track A
  phase: "3"
  headline: QR2 ensemble reaches walk-forward RMSE 0.01738 against HAR 0.01740 (Diebold-Mariano p = 0.98, parity); no quantum advantage is claimed
---

# Artemis QRC volatility skill (GIC 2026 Phase 3)

This skill reproduces the Phase 3 submission: a fixed transverse-field Ising quantum
reservoir with a partial-trace memory channel, read out by a degree-2 polynomial ridge
regressor, forecasting one-month-ahead realised volatility of the S&P 500. Only the readout
is trained, so there is no variational loop. The same circuit is executed on four surfaces
(exact statevector, Aer, IonQ simulator, IBM hardware) so that differences are attributable
to the execution surface rather than to the method.

Everything below runs from the repository root, which is the directory containing
`pyproject.toml` and `experiments/`.

## Step 1: install

```bash
pip install -r requirements.txt
```

Takes about a minute. No GPU, no credentials.

## Step 2: verify correctness before trusting any number

```bash
pytest -q
```

Nine tests, roughly twenty seconds. The load-bearing one checks that the gate-based circuit
reservoir reproduces the exact density-matrix reservoir, so the residual is Trotter error
alone. If this fails, stop; nothing downstream is meaningful.

## Step 3: regenerate the headline table

```bash
python experiments/compute_baselines.py
```

Roughly fifteen seconds. Writes `results/baselines/baselines.json` and prints the walk-forward
comparison over the 101-month test set: QR2, QR1, HAR, the matched-readout ESN-8, and
persistence, with RMSE, QLIKE and Mincer-Zarnowitz calibration. Expect QR2 RMSE 0.01738 and
HAR 0.01740. Note that QR2 does not win every loss: HAR and ESN-8 both edge it on QLIKE.

## Step 4: re-derive the hardware results from raw device output

```bash
python experiments/verify_hardware.py
```

Roughly ten seconds. Loads the raw per-month single-qubit expectation values that IonQ and IBM
actually returned, redoes the blending and walk-forward forecast from scratch, and compares
every hardware row against the committed summaries. It exits non-zero if any value has
drifted, so it is safe to use as a gate in CI or before submitting.

## Step 5: simulator studies and benchmarks (optional, no credentials)

```bash
python experiments/studies/study_qr2_all.py all      # scaling, encoding, shots, noise, Trotter
python experiments/benchmarks/mnist_benchmark.py     # cross-domain sanity benchmark
python experiments/benchmarks/regime_classification.py
python experiments/benchmarks/oxford_man_check.py    # second dataset, robustness
```

`study_qr2_all.py` also accepts a single study name in place of `all`, for example
`python experiments/studies/study_qr2_all.py noise`. Costs are modest except the
reservoir-size sweep, where the density-matrix reference scales as 4^n: about 0.4 s at n = 6,
5 s at n = 8 and 232 s at n = 10.

## Step 6: figures and artifacts

```bash
python experiments/make_figures.py all     # figures/, including the paper's fig1 to fig6
python experiments/make_artifacts.py       # logical QASM and circuit diagrams
```

The figure script reads the committed result JSONs strictly and raises if a key is missing,
so a figure can never silently display a stale hardcoded number.

## Step 7: cloud execution (needs credentials)

IonQ through qBraid, which reads the credential from the Lab environment so no key appears in
source:

```bash
# shallow configuration matched to the IBM runs: Trotter 1, window 2, 200 shots, 12 months
python experiments/hardware/run_ionq.py --backend ionq_sim --npoints 12 --shots 200 \
    --trotter 1 --window 2 --no-reset --ensemble
```

The shallow runs finish in minutes. The deep 20-month ensemble run (Trotter 8, window 12,
5000 shots) takes about an hour on the cloud simulator. Use `--backend ionq_qpu` for a real
device and keep `--npoints` and `--shots` modest, since cost scales as circuits times shots.

IBM, after saving an account once with `QiskitRuntimeService.save_account(...)`:

```bash
python experiments/hardware/run_ibm.py --backend ibm_marrakesh --npoints 12 --shots 200 \
    --trotter 1 --window 2 --no-reset --ensemble
```

Device time is minutes; queue time varies from minutes to hours. Results land under
`results/hardware/`, and our own executions are recorded in `artifacts/ibm_runs/` with job
identifiers that can be looked up on the IBM Quantum platform.

## What good looks like

`pytest` passes, `compute_baselines.py` prints QR2 at RMSE 0.01738 against HAR at 0.01740, and
`verify_hardware.py` exits zero. At that point every number in the paper and README has been
regenerated on your machine, except the hardware rows, which are recorded rather than
re-runnable because device noise varies between executions.

## Scope and honesty notes

The result is parity with HAR, not advantage: the Diebold-Mariano test returns p = 0.98, and
with 101 monthly observations the test has limited power. On hardware the ensemble does not
improve mean accuracy; it roughly halves run-to-run variability. QR2 carries sixteen features
against the ESN's eight, a capacity difference a dimension-matched control should close. No
quantum advantage is claimed anywhere in this work.
