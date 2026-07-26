# Archived IBM hardware runs (superseded)

Earlier `ibm_marrakesh` runs, kept for transparency. Canonical results are one
level up in `results/hardware/ibm/`.

| File | What it was | Superseded by |
|------|-------------|---------------|
| `ibm_marrakesh_forecast_tiers_DEPTHONLY_superseded*` | First multi-tier attempt where only the depth study completed | `ibm_marrakesh_forecast_tiers.json` (all four tiers) |
| `ibm_marrakesh_study_ABCD_55circuit_superseded*` | First multi-scenario study: depth p=1..3, shots to 4000, 5 repeats (55 circuits) | `ibm_marrakesh_study_ABCD_canonical.json` (p=1..5, shots to 16000, 8 repeats, 122 circuits) |

## Why the 55-circuit study was superseded

The 55-circuit run suggested a clean monotonic depth trend. The larger 122-circuit
run with more repeats showed this did NOT hold: depth dependence is comparable to
run-to-run device-noise variability. Keeping both documents that the depth
conclusion changed once more repeats were collected -- itself evidence about
hardware reproducibility.
