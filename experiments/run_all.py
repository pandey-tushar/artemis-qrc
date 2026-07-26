"""
Run all Phase 3 studies and write results/simulator/*.json.

Local (simulator) studies run here / on qBraid CPU. The IonQ simulator and QPU
runs are launched separately with hardware/run_ionq.py once qBraid credentials are set.

Args let you trade rigor for speed:
    --step N   subsample the 101-month test window (default 1 = full; use 4-8 for
               a quick pass). Full scope reproduces the paper numbers.
"""
import sys as _sys, os as _os  # artemis_qrc path shim
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "src", "artemis_qrc"))
import argparse
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'studies'))
import study_scaling, study_encoding, study_shots, study_noise, study_trotter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--sizes", default="6,8,10,12")
    args = ap.parse_args()
    print("== scaling =="); study_scaling.main(sizes=tuple(int(x) for x in args.sizes.split(",")))
    print("== encoding =="); study_encoding.main()
    print("== shots =="); study_shots.main(step=args.step)
    print("== noise =="); study_noise.main(step=max(args.step, 2))
    print("== trotter =="); study_trotter.main(step=max(args.step, 2))
    print("\nAll studies complete -> results/simulator/")


if __name__ == "__main__":
    main()
