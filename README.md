# Artemis QRC — Quantum Reservoir Computing for Volatility Forecasting

Forecasting one-month-ahead realized volatility of the S&P 500 with a fixed quantum reservoir
and a small classical readout. Built for **Global Industry Challenge 2026, Phase 3, Track A**
by Team Artemis.

The short version: in exact simulation the reservoir matches HAR and an echo-state network
(RMSE **0.0174**). On IBM hardware it does not, because device noise at the depths we can run
inflates the error by nearly 90%. We report that. There is no quantum
advantage here, and the point of the repository is to let you check that claim yourself, from
exact simulation all the way to the raw output of a real QPU.

[![Launch on qBraid](https://qbraid-static.s3.amazonaws.com/logos/Launch_on_qBraid_white.png)](https://account.qbraid.com/?gitHubUrl=https://github.com/Vanshaj0429/artemis-qrc.git)

```
qBraid Lab · Python ≥3.10 · Qiskit ≥2.0 · IonQ (qBraid) + IBM (Qiskit Runtime) · 9 tests · 45 figures
```

![QR2 forecast with real IBM hardware months overlaid](figures/paper_figures/fig4_ibm_hardware.png)
*The whole result in one picture: the QR2 forecast tracks realized volatility across the test set,
and the twelve months executed on `ibm_marrakesh` (dots) scatter off the noiseless line. That
deviation is the device-noise gap the paper quantifies.*

- **Paper:** `paper/` (5-page technical write-up, the primary read)
- **One reservoir, four backends:** the same circuit runs on statevector, Aer, IonQ, and IBM unchanged
- **Two models:** QR1 (single reservoir) and QR2 (two-reservoir ensemble, our headline)
- **Everything is committed:** every number and figure regenerates from `results/`, and the real IBM job IDs are in `artifacts/`

## Quickstart (about a minute)

```bash
pip install -r requirements.txt
pytest -q                                   # 9 correctness tests, ~20 s
python experiments/compute_baselines.py     # reproduces the headline table below, ~15 s
python experiments/verify_hardware.py       # recomputes hardware RMSEs from raw device output, ~10 s
```

The third command runs the exact reservoir and the classical baselines on CPU and prints the
top of the table below. The fourth loads the raw per-month `<Z>` values each device returned,
redoes the blending and walk-forward forecast from scratch, and checks every hardware row
against the committed summaries. No credentials, no GPU, no cloud. If both pass, every number
in this README is verified on your machine.

## Demo app (optional)

[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://artemis-qrc.streamlit.app/)

An interactive Streamlit companion to the repository: browse the cross-surface results, the
design studies, and all 51 figures; rerun the headline table and the raw-output hardware
verification live from buttons; and drive the exact reservoir with sliders (evolution time,
seed, reservoir size) to watch the full 101-month walk-forward forecast recompute in seconds
against the HAR line. It reads the same `results/` files as the paper and figures, so it
cannot drift from them. Not a challenge deliverable.

```bash
pip install streamlit
streamlit run app.py
```

## Results

Every forecast uses the same expanding-window walk-forward split and the same polynomial-ridge
readout, so the only thing that changes between rows is the feature map and the execution
surface. Lower RMSE is better.

| Model / surface | RMSE | vs HAR | What it shows |
|---|---:|---:|---|
| **QR2 statevector** (exact) | **0.0174** | +0% | ensemble headline, level with classical |
| HAR (classical) | 0.0174 | — | standard volatility baseline |
| ESN-8 (classical) | 0.0174 | +0% | classical reservoir, matched readout |
| QR1 statevector (exact) | 0.0190 | +9% | single reservoir |
| Persistence | 0.0194 | +12% | last-month floor |
| QR2 IonQ-sim (deep) | 0.0200 | +15% | survives shot noise |
| QR1 IonQ-sim (deep) | 0.0268 | +54% | single reservoir under shot noise |
| QR1 IBM QPU (shallow) | 0.0316 | +81% | real device |
| QR2 IBM QPU (shallow) | 0.0328 | +88% | ensemble breaks under device noise |

Two results are worth pulling out. The ensemble recovers the accuracy the single reservoir
loses under noise, and on hardware it roughly halves the run-to-run variance even where it does
not improve the mean. The cross-surface experiment holds the circuit fixed and swaps only the
backend, which isolates the IBM degradation as device noise rather than circuit approximation or
sampling: QR2 goes 0.023 (statevector) → 0.018 (IonQ-sim, shot noise only) → 0.033 (IBM, shot
plus device noise). The `ibm_marrakesh` runs are shallow (Trotter 1, window 2) and still
transpile to depth 403 on heavy-hex, which is where the noise comes from.

Where each row comes from: the statevector and classical rows are written by
`compute_baselines.py` to `results/baselines/baselines.json`; the IonQ rows live in
`results/hardware/ionq/*_summary.json` and the IBM rows in `results/hardware/ibm/`, each backed
by a raw per-month feature file that `verify_hardware.py` recomputes them from. Reproduce any
row with the matching command in [Reproducing everything](#reproducing-everything).

## Architecture

The reservoir is a fully-connected transverse-field Ising system on 8 qubits, 3 input and 5
hidden:

```
H = Σ_{i<j} J_ij X_i X_j  +  v Σ_i Z_i        J_ij ~ U(0,1) seeded, v = 1
```

The `X_i X_j` terms entangle the qubits and generate the nonlinearity; the random couplings
give the reservoir a varied response the way random weights do in a classical echo-state
network; the transverse field `v Σ Z_i` adds a competing energy scale so the dynamics stay off
a trivial classical basis. Nothing in the Hamiltonian is ever trained.

One forecasting step runs in four moves. First the input qubits are reset to `|0>`. This is
the only non-unitary step and it is load-bearing: it discards the previous input while the
hidden register carries history forward, which is what gives the reservoir fading memory (a
purely unitary reservoir is reversible and never forgets, so it cannot satisfy the echo-state
property). Second, each scaled feature `x in [0,1]` is encoded as an `RY(π x)` rotation on its
input qubit, using the full Bloch meridian without wrapping. Third, the whole register evolves
under `exp(-iHτ)` with `τ = 10`, which is where input and memory mix. Fourth, the single-qubit
expectations `<Z_i>` on all 8 qubits are read out as the feature vector. Because the reset
discards a subsystem, the state is mixed, so the exact reference implementation evolves a
density matrix rather than a statevector; that is both the physically correct object and the
natural one once noise channels enter.

The readout is the only trained component: the 8 features (16 for the ensemble) are expanded
to degree-2 polynomials so pairwise products are available, and ridge regression with
`α = 1e-3` maps them to next month's volatility. Ridge rather than plain least squares because
the polynomial features are correlated and the monthly sample is small. The readout is refit
at every walk-forward step on data up to that month only.

QR2, the headline model, runs two reservoirs, `τ = 10` with seed 42 and `τ = 5` with seed 43,
and concatenates their features into a 16-dimensional vector before the same readout. The
faster member gives the readout a second timescale the single reservoir does not carry, and
averaging over two independent reservoirs damps noise, which turns out to be the operative
property on hardware. The ensemble doubles the circuit count, never the qubit count: the
members are separate 8-qubit circuits whose measured features are concatenated classically.

For execution the same reservoir is compiled once to standard gates: the `RY` encodings, a
Trotterised `exp(-iHτ)` built from `RXX` and `RZ` layers (`p` slices), and `Z`-basis
measurement, with a bounded memory window `W` that unrolls the last `W` months so circuit
depth stays constant per forecast step. Everything decomposes to `RX`/`RY`/`RZ`/`CX`, so the
identical circuit runs on the statevector simulator, Aer, IonQ, and IBM with nothing but the
backend swapped. The circuit is verified against the exact density-matrix reservoir; the
residual is pure Trotter error and falls as `p` grows. That single-definition, many-surfaces
design is what makes the cross-surface comparison apples-to-apples. Full derivation is in the
paper.

## Resource estimates

| Configuration | Qubits | Logical depth | IBM transpiled depth | Shots | Circuits per run |
|---|---:|---:|---:|---:|---:|
| Shallow forecast (p=1, W=2, 12 mo) | 8 | 111 | 403 (heavy-hex, opt 3) | 200 | 12 (QR1) / 24 (QR2) |
| Deep forecast (p=8, W=12, 20 mo) | 8 | 4080 | not run (decoheres) | 5000 | 20 (QR1) / 40 (QR2) |
| IBM characterization study | 8 | 111–555 | 403–2000 | 200–16384 | 122 (QR1) / 244 (QR2) |
| Aer design studies | 6–10 | varies | n/a | 8192 | one per test month |

QR2 always doubles the circuit count, never the qubit count: the two ensemble members are
separate 8-qubit circuits whose measured features are concatenated classically. The deep
configuration is why hardware runs are shallow; at logical depth 4080 the transpiled circuit is
far past the coherence budget of current superconducting devices, which the depth study measures
directly.

## Experiment design

The structure of the experiments follows from three commitments made up front. Evaluation is
an expanding-window walk-forward with a temporal 234/101 split, refit at every test month on
data up to that month; volatility is a time series, so shuffled cross-validation would leak
the future and nothing here uses it. Baselines are matched rather than nominal: the echo-state
network runs through the same polynomial-ridge readout and the same walk-forward protocol as
the reservoir, so the only difference in that comparison is the feature map itself, with HAR
as the domain-standard benchmark and persistence as the floor any useful model must clear.
And both models run side by side at every stage, QR1 as the clean single-reservoir probe and
QR2 as the headline, so the ensemble's contribution is visible in every study rather than
asserted at the end.

The circuit runs in two deliberate regimes. The deep configuration (`p = 8`, `W = 12`) is the
closest the sampled circuit gets to the exact reservoir and shows the best the method can do
under sampling alone; it is only feasible where there is no real device noise. The shallow
configuration (`p = 1`, `W = 2`, no-reset) is what hardware depth budgets force, and holding
it byte-identical across surfaces is what makes the cross-surface experiment valid. The four
design studies split the same way: reservoir size and encoding density characterise the
design (is the reservoir large enough, is one upload of the input enough), while shot budget
and simulated noise characterise executability (how many measurements are needed, what noise
does to the forecast), with the Trotter study bridging the two by measuring how much depth
the approximation actually needs.

The hardware window is the most recent 12 test months: recent enough to matter, long enough
to blend into the full-series forecast and measure an honest RMSE, and small enough to keep
QPU cost bounded. Everything funnels toward one designed control experiment: fix the shallow
circuit, forecast the same 12 months on statevector, IonQ simulator, and IBM, and vary
nothing but the surface, so that any difference in the result is attributable to noise by
construction. Every run writes a JSON to `results/`, and all analysis and figures read from
those files, which is what makes the whole structure checkable after the fact.

## Runs

Forecast runs across surfaces. Statevector rows are exact (no shots); all shallow runs use
the no-reset variant; QR2 rows execute two circuits per month (seeds 42 and 43).

| Run | Surface | Model | p | W | Shots | Months | RMSE | Result file |
|---|---|---|---:|---:|---:|---:|---:|---|
| Exact deep | statevector | QR1 | exact | full | exact | 101 | 0.0190 | `baselines/baselines.json` |
| Exact deep | statevector | QR2 | exact | full | exact | 101 | **0.0174** | `baselines/baselines.json` |
| Exact shallow | statevector | QR1 | 1 | 2 | exact | 12 | 0.0323 | `hardware/statevector_shallow/statevector_shallow_12mo.json` |
| Exact shallow | statevector | QR2 | 1 | 2 | exact | 12 | 0.0231 | `hardware/statevector_shallow/statevector_shallow_12mo.json` |
| IonQ deep | ionq_sim | QR1 | 8 | 12 | 5000 | 20 | 0.0268 | `hardware/ionq/ionq_sim_run_np20_s5000_t8_w12_summary.json` |
| IonQ deep | ionq_sim | QR2 | 8 | 12 | 5000 | 20 | 0.0200 | `hardware/ionq/ionq_sim_qr2_run_np20_s5000_t8_w12_summary.json` |
| IonQ shallow | ionq_sim | QR1 | 1 | 2 | 200 | 12 | 0.0310 | `hardware/ionq/ionq_sim_qr1_run_np12_s200_t1_w2_summary.json` |
| IonQ shallow | ionq_sim | QR2 | 1 | 2 | 200 | 12 | 0.0179 | `hardware/ionq/ionq_sim_qr2_run_np12_s200_t1_w2_summary.json` |
| IBM shallow | ibm_marrakesh | QR1 | 1 | 2 | 200 | 12 | 0.0316 | `hardware/ibm/ibm_marrakesh_forecast_tiers.json` |
| IBM shallow | ibm_marrakesh | QR2 | 1 | 2 | 200 | 12 | 0.0328 | `hardware/ibm/ibm_marrakesh_qr2_run_np12_s200_t1_w2_summary.json` |

Characterisation, baselines, and cross-task runs. These vary one axis at a time around the
fixed configurations above.

| Run | Surface | What varies | Fixed settings | Output |
|---|---|---|---|---|
| Scaling study | statevector | n = 6, 8, 10 | seeds 42 and 7 averaged | `simulator/scaling.json`, `simulator/qr2_scaling.json` |
| Encoding study | statevector | k = 1, 2, 3 | n = 8, τ = 10 | `simulator/encoding.json`, `simulator/qr2_encoding.json` |
| Shot study | Aer | shots ladder | 8192-shot reference | `simulator/shots.json`, `simulator/qr2_shots.json` |
| Noise study | Aer | depolarising low/mid/high | 8192 shots | `simulator/noise.json`, `simulator/qr2_noise.json` |
| Trotter study | statevector | p sweep | τ = 10 | `simulator/trotter.json`, `simulator/qr2_trotter.json` |
| IBM study A-D | ibm_marrakesh | shots 200-16384, depth, window, 15 repeats | shallow base | `hardware/ibm/ibm_marrakesh_study_ABCD_canonical.json` and `_qr2_` |
| Classical baselines | CPU | HAR, ESN-8, persistence | 101-month walk-forward | `baselines/baselines.json` |
| MNIST benchmark | statevector | q = 6, 8 | same reservoir, linear classifier | `benchmarks/mnist_q6.json`, `benchmarks/mnist_q8.json` |
| Oxford-Man check | statevector | independent .SPX series | QR2 vs persistence | `benchmarks/oxford_man_robustness.json` |
| Regime classification | statevector | 3-class task | same features | `benchmarks/regime_classification.json` |

The QR2 simulator studies were run at a coarser walk-forward stride to bound wall time, which
their `_note` fields record. All result-file paths above are relative to `results/`.

Parameter glossary:

| Symbol | Meaning | Values used |
|---|---|---|
| `n` | reservoir qubit count (3 input + hidden) | 8 default; 6-10 in scaling |
| `τ` | evolution time per step | 10 (QR1); 10 and 5 (QR2 members) |
| `v` | transverse-field strength | 1 |
| `J_ij` | random couplings, `U(0,1)`, fixed by seed | seeds 42, 43; 42 and 7 in scaling |
| `p` | Trotter steps approximating `exp(-iHτ)` | 1 shallow, 8 deep, swept in the Trotter study |
| `W` | memory window: past months the circuit unrolls | 2 shallow, 12 deep |
| `k` | input re-uploads per step | 1 default; 1-3 in the encoding study |
| shots | measurements per circuit | 200 shallow, 5000 deep, 8192 Aer, 200-16384 IBM ladder |
| months | test months executed on that surface | 12 shallow, 20 deep, 101 exact |
| no-reset | hardware variant without mid-circuit reset | all shallow runs |
| `α` | ridge regularisation in the readout | 1e-3 |

## Hardware

The reservoir is dense, every qubit coupled to every other, so the ideal hardware is a
trapped-ion processor: the qubits are ions in a shared trap, coupled through common motional
modes, and any pair can interact directly. On such a device our `J_ij` compiles with no
routing overhead at all. An IonQ QPU of that class (Forte generation) was not available to us
within the Phase 3 execution window, and it remains the device this architecture is built
for.

What we had access to shaped the design rather than weakened it. The IonQ simulator, through
qBraid Lab, preserves exactly the all-to-all compilation an IonQ device would give and adds
shot noise only, which makes it the clean sampling-noise surface. Real-device execution ran
on IBM's `ibm_marrakesh`, a 156-qubit Heron r2 processor reached through Qiskit Runtime.
Superconducting devices of this family arrange their qubits on a heavy-hexagonal lattice, a
sparse planar topology in which each qubit is wired to at most two or three fixed nearest
neighbours; any interaction between non-adjacent qubits has to be synthesised by inserting
SWAP gates that walk quantum states across the chip step by step. That routing is what
inflates our shallow circuit from logical depth 111 to transpiled depth 403, and its cost is
one of the things the hardware measurements quantify.

Together the two surfaces bracket the noise sources: statevector has none, IonQ-sim has
sampling only, IBM has sampling plus a real device, which is precisely the ladder the
cross-surface experiment needs. The same runner targets a real IonQ QPU unchanged
(`--backend ionq_qpu`) whenever access opens up.

## Discussion of results

The statistically clean finding is parity. QR2 at 0.01738 against HAR at 0.01740 gives a
Diebold-Mariano p-value of 0.98: indistinguishable, and stated as such. The matched-readout
ESN-8 lands at the same level, which cuts both ways and we say so; at 8 classically
simulable qubits there is no evidence the quantum feature map beats an equally sized
classical one, only that it keeps pace. Two further comparisons are suggestive rather than
conclusive: QR2 against persistence gives p = 0.067 and against QR1 gives p = 0.062, both
short of the conventional bar because 101 monthly observations carry limited power. The
scaling study points the right way (0.0180, 0.0174, 0.0170 at n = 6, 8, 10) and is reported
as a favourable trend, since differences of that size are within statistical noise here.

Hardware sharpens the story. Under shot noise alone on the IonQ simulator the ensemble stays
close to its noiseless accuracy, so sampling is not the obstacle. On `ibm_marrakesh` the
forecast degrades by 88% relative to HAR, and the ensemble's noiseless advantage does not
survive. What the ensemble does buy on the device is stability: across fifteen repeated runs
its spread is 12% against QR1's 20%, and its device-noise floor is lower (0.044 versus 0.049
in mean feature gap). For anyone who has to act on a model's output, a forecast that lands in
the same place twice is worth something even at equal mean error.

The cross-surface experiment is what turns these observations into an attribution. With the
shallow circuit held fixed, QR2 moves from 0.0231 on statevector to 0.0179 on the IonQ
simulator and 0.0328 on IBM, while QR1 barely moves at all, which says the single reservoir
is limited by the shallow approximation before noise even enters. Only the surface varied, so
the IBM degradation is device noise by construction: the gap to classical baselines is
noise-limited, not method-limited. One negative result deserves emphasis because it is
useful: robustness to simulated depolarising noise did not transfer to the real device, a
concrete reminder that idealised noise models understate real execution.

Two limitations bound the claims. The 101-month test set caps statistical power, so parity is
the strongest statement the data supports. And QR2 carries sixteen features against the
ESN's eight, a capacity difference a dimension-matched control should close in future work.
Within those bounds the outlook is measured rather than hoped: with the circuit fixed,
shot noise alone leaves accuracy essentially unchanged while real device noise degrades it,
so performance improves along exactly the axis hardware roadmaps target, two-qubit fidelity and routing overhead, and the
cross-surface measurements give the explicit path along which that gap closes.

## Repository layout

```
src/artemis_qrc/          the library (10 modules, importable, hardware-agnostic)
├── qrc.py                exact density-matrix reservoir
├── circuit_reservoir.py  the same reservoir as a Qiskit circuit
├── backend.py            one interface over statevector / Aer / IonQ / IBM
├── pipeline.py           feature builders, walk-forward forecast, QR2 ensemble
├── readout.py            polynomial-ridge readout (the only trained component)
├── baselines.py          HAR, echo-state network, persistence
├── metrics.py            RMSE, QLIKE, Mincer-Zarnowitz calibration
├── data.py               S&P 500 loading, HAR-style features
└── analysis.py           shared analysis helpers

experiments/
├── compute_baselines.py  classical baselines + exact headline → results/baselines/
├── verify_hardware.py    recomputes hardware RMSEs from committed raw device output
├── studies/              scaling, encoding, shots, noise, trotter (QR1 and QR2)
├── hardware/             run_ionq.py, run_ibm.py, run_ibm_study.py
├── benchmarks/           MNIST, Oxford-Man, regime-classification cross-task checks
├── make_figures.py       regenerates all 45 figures from results/
└── make_artifacts.py     regenerates QASM and circuit diagrams

results/                  committed outputs — the source of every number and figure
├── baselines/            classical baselines (single source of truth)
├── simulator/            design-study results (QR1 and QR2)
├── hardware/             IonQ + IBM forecasts, studies, cross_surface_shallow.json
└── benchmarks/           cross-task results

artifacts/                real hardware job records (IBM job IDs, transpiled QASM, diagrams)
figures/                  individual / comparisons / synthesis / paper_figures (fig1-6 = the paper's figures)
paper/                    the 5-page technical paper
tests/                    circuit-vs-exact correctness (9 tests)
app.py                    optional Streamlit demo: explorer, live verification, playground
data/                     sp500_daily.csv and the prepared dataset
```

## Data

Both datasets ship in `data/` so judges need no external access, and both are public. The main
series is S&P 500 daily closes (`sp500_daily.csv`, Yahoo Finance, ticker ^GSPC), aggregated to
335 months of realized volatility from January 1991 to November 2018, split 234 train / 101
test on time order. The robustness check uses `oxford_man_rv.csv`, the .SPX 5-minute realized
volatility series from the Oxford-Man Institute realized library; the original site has been
retired, so the file is committed here and public mirrors exist on Kaggle and GitHub.
`vix_daily.csv` (CBOE VIX, also via Yahoo Finance) supports an optional implied-volatility
feature in the data pipeline and is committed for completeness.

## Setup

Developed on qBraid Lab; runs anywhere the dependencies install.

```bash
pip install -r requirements.txt        # or: pip install -e .
```

Python 3.10 or newer. `pytest` is a dev-only dependency; install it with `pip install pytest` if
the test command fails to find it. Hardware runs need credentials (see below); nothing else does.

## Reproducing everything

Commands are grouped by what they need. Run from the repository root.

### Runs anywhere, no credentials

```bash
pytest -q                                          # correctness: circuit reproduces exact reservoir
python experiments/compute_baselines.py            # -> results/baselines/baselines.json (headline table)
python experiments/verify_hardware.py              # recomputes all hardware RMSEs from raw device output
python experiments/studies/study_scaling.py        # -> results/simulator/scaling.json (RMSE falls with n)
python experiments/studies/study_encoding.py       # -> results/simulator/encoding.json (k=2 best for QR1)
python experiments/studies/study_shots.py          # -> results/simulator/shots.json (converges by ~2k shots)
python experiments/studies/study_noise.py          # -> results/simulator/noise.json (QR1 climbs under noise)
python experiments/studies/study_trotter.py        # -> results/simulator/trotter.json (error falls with p)
python experiments/studies/study_qr2_all.py all     # -> results/simulator/qr2_*.json (all five, ensemble)
python experiments/benchmarks/mnist_benchmark.py         # -> results/benchmarks/mnist_q*.json
python experiments/benchmarks/regime_classification.py   # -> results/benchmarks/regime_classification.json
python experiments/benchmarks/oxford_man_check.py         # -> results/benchmarks/oxford_man_robustness.json
python experiments/make_figures.py all             # -> figures/ (45 plots; paper_figures/fig1-6 are the paper's)
```

`study_qr2_all.py` also takes a single study name in place of `all`, for example
`python experiments/studies/study_qr2_all.py noise`.

### IonQ (needs qBraid)

IonQ runs go through qBraid, which reads your credential from the Lab environment; no key is
passed in source. Set `QBRAID_SIM_ID` or `QBRAID_QPU_ID` to pick a specific device. The `ionq_*`
backend names are legacy labels kept for continuity with our earlier runs; the qBraid target
itself is device-agnostic.

```bash
# deep run: Trotter 8, window 12, 5000 shots, 20 months (single, then ensemble)
python experiments/hardware/run_ionq.py --backend ionq_sim --npoints 20 --shots 5000 --trotter 8 --window 12
python experiments/hardware/run_ionq.py --backend ionq_sim --npoints 20 --shots 5000 --trotter 8 --window 12 --ensemble

# shallow run matched to IBM: Trotter 1, window 2, 200 shots, 12 months
python experiments/hardware/run_ionq.py --backend ionq_sim --npoints 12 --shots 200 --trotter 1 --window 2 --no-reset --ensemble
```

Output lands in `results/hardware/ionq/`. Expect the deep 20-month run to take about an hour on
the cloud simulator (40 circuits at 5000 shots for the ensemble); the shallow runs finish in
minutes. Use `--backend ionq_qpu` for a real device, and keep `--npoints` and `--shots` modest
there: QPU cost scales with circuits times shots, and the shallow 12-month ensemble run already
submits 24 circuits.

### IBM (needs an IBM Quantum account)

Install the runtime client with `pip install qiskit-ibm-runtime` if it is not already present
(it ships in `requirements.txt`). Save your account once, then run. The `--channel` flag covers
IBM's 2025–2026 channel migration;
if `ibm_quantum` errors, try `ibm_cloud` or `ibm_quantum_platform`.

```python
# one-time, in Python:
from qiskit_ibm_runtime import QiskitRuntimeService
QiskitRuntimeService.save_account(channel="ibm_quantum", token="YOUR_TOKEN",
                                  instance="YOUR_CRN", overwrite=True)
```

```bash
# shallow forecast on ibm_marrakesh: Trotter 1, window 2, 200 shots, 12 months
python experiments/hardware/run_ibm.py --backend ibm_marrakesh --npoints 12 --shots 200 --trotter 1 --window 2 --no-reset --ensemble

# characterisation study: shots, depth, window, repeatability
python experiments/hardware/run_ibm_study.py --backend ibm_marrakesh --ensemble
```

Output lands in `results/hardware/ibm/`. QPU time per batch is minutes, but queue time on
`ibm_marrakesh` varies from minutes to hours depending on load, and the characterization study
submits 244 circuits for the ensemble, so plan for it to run unattended. Our own runs are
recorded under `artifacts/ibm_runs/` with job IDs you can look up on the IBM Quantum platform.

### Artifacts

```bash
python experiments/make_artifacts.py            # logical QASM + circuit diagrams
python experiments/make_artifacts.py --ibm      # IBM-transpiled QASM (run on qBraid)
```

## Reproducibility and gotchas

- **Classical and exact results are seeded and bit-reproducible.** Re-running
  `compute_baselines.py` or any statevector study gives identical numbers.
- **Hardware results are not bit-reproducible.** QPU noise varies between runs, so re-running an
  IonQ or IBM command produces a new, similar result rather than an identical one. The committed
  files in `results/hardware/` and the job records in `artifacts/` are the record of the specific
  executions the paper reports.
- **You can verify the hardware numbers without a QPU.** Run
  `python experiments/verify_hardware.py`: it loads the raw per-month `<Z>` values committed in
  `results/hardware/`, redoes the feature gaps, blending, and walk-forward RMSE for all six
  hardware runs, and exits non-zero if any recomputed value drifts from its committed summary.
- **The committed `results/` tree is the exact input to the paper.** When publishing, tag the
  submission commit (for example `phase3-final`) so the paper numbers stay pinned to the state
  that produced them.
- **`pip install pytest`** if the test command cannot find pytest; it is intentionally not in the
  runtime requirements.
- **IBM-transpiled QASM must be regenerated on qBraid** with `make_artifacts.py --ibm`, since the
  transpilation targets the live `ibm_marrakesh` coupling map.

## Disclosure and references

Large language model assistants were used for code support and writing, as the challenge permits
and requires us to disclose; the design, analysis, and technical contribution are the team's own.
The architecture follows Fujii and Nakajima (Phys. Rev. Applied 8, 024030, 2017) for the quantum
reservoir and Li et al. (arXiv:2505.13933, 2025) for its application to realized-volatility
forecasting. All data is public: S&P 500 daily closes and the Oxford-Man realized volatility
library.

## License

MIT, see `LICENSE`.

## Team

Team Artemis — Vanshaj Bindal, Tushar Pandey, Tanya Keshari
Contact: vanshajbindal98@gmail.com · github.com/Vanshaj0429/artemis-qrc
