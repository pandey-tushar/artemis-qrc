# QR1 (single-reservoir) IBM hardware runs

These are the real IBM Quantum Platform artifacts for the **QR1** model:
a single reservoir, tau=10, seed=42, no-reset variant. Every hardware run to date
(single point, forecast, and the multi-scenario study) used QR1.

- `run1/` — single proof-of-execution point (1 job)
- `run3/` — the forecast + tiers run (4 jobs)
- `run5/` — the 122-circuit characterization study (7 batched jobs + session record)
- `JOB_INDEX.csv` — all 12 real jobs (run, job_id, backend, cost, created)

The QR2 (ensemble) equivalents, once run, will live in `../qr2/`.
