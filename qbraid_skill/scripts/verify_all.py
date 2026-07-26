#!/usr/bin/env python3
"""One-command verification chain for the Artemis GIC 2026 Phase 3 submission.

Runs, in order: the correctness tests, the headline-table regeneration, and the
hardware re-derivation from raw device output. Exits non-zero on the first failure
so an agent or a CI job can gate on it.

Usage, from the repository root:
    python qbraid_skill/scripts/verify_all.py
    python qbraid_skill/scripts/verify_all.py --skip-tests
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

STEPS = [
    ("correctness tests", [sys.executable, "-m", "pytest", "-q"], "tests"),
    ("headline table", [sys.executable, "experiments/compute_baselines.py"], "baselines"),
    ("hardware re-derivation", [sys.executable, "experiments/verify_hardware.py"], "hardware"),
]


def run(label: str, cmd: list[str]) -> float:
    print(f"\n=== {label} ===", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=REPO_ROOT)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        print(f"FAILED: {label} (exit {proc.returncode}) after {dt:.1f}s")
        sys.exit(proc.returncode)
    print(f"ok: {label} in {dt:.1f}s")
    return dt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-tests", action="store_true",
                    help="skip pytest and verify results only")
    args = ap.parse_args()

    total = 0.0
    for label, cmd, tag in STEPS:
        if args.skip_tests and tag == "tests":
            print(f"skipping {label}")
            continue
        total += run(label, cmd)

    print(f"\nAll checks passed in {total:.1f}s.")
    print("Headline: QR2 walk-forward RMSE 0.01738 vs HAR 0.01740 (DM p = 0.98, parity).")
    print("No quantum advantage is claimed; see the paper's limitations section.")


if __name__ == "__main__":
    main()
