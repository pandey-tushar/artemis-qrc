# QR2 (ensemble) IBM hardware runs

Real IBM Quantum Platform artifacts for the **QR2 ensemble** model (two reservoirs:
tau=10 seed 42 + tau=5 seed 43, features concatenated to 16 dims). All configs match
the QR1 runs exactly except for single-vs-ensemble, so QR1/QR2 are directly comparable.

- `forecast_run/` — 12-month QR2 forecast (shallow p=1, w=2, no-reset, 200 shots)
- `study_run/` — the QR2 multi-scenario study (A/B/C/D: shots/depth/window/reproducibility)

Corresponding result JSONs: `results/hardware/ibm/ibm_marrakesh_qr2_*.json`
