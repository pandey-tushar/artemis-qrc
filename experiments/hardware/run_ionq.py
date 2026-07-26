"""
IonQ validation run with per-point checkpointing, resume, and retry.

Executes the reservoir on the IonQ simulator or IonQ Forte-1 (via qBraid) for a
small number of test-window timesteps, and reports the honest hardware-vs-exact
gap. Designed to survive flaky servers:

  * CHECKPOINTING -- each timestep's feature vector is written to a checkpoint
    file the instant it completes. A crash costs at most one point.
  * RESUME -- on restart with the same settings, already-computed points are
    loaded from the checkpoint and skipped; only missing points are submitted.
  * RETRY -- each job submission is retried a few times on transient errors
    (queue timeout, server 5xx) before that point is marked failed and skipped;
    failed points can be filled in by simply re-running the same command.

The saved checkpoint (results/hardware/ionq/ckpt_<tag>.json) is the durable artifact: the
final summary is derived from it, so the result does not depend on any single
run finishing in one shot. Run once, keep the checkpoint, build the paper on it.

Usage (on qBraid Lab; IonQ credential pre-configured, key never in source):
    python run_ionq.py --backend ionq_sim --npoints 12 --shots 2000 --trotter 8
    python run_ionq.py --backend ionq_qpu --npoints 2 --shots 1000 --trotter 4
    # re-run the SAME command after a crash -> it resumes and fills gaps
"""
import sys as _sys, os as _os  # artemis_qrc path shim
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "..", "src", "artemis_qrc"))
import os
import argparse, json, time
from pathlib import Path
import numpy as np

from pipeline import load_dataset, exact_features, exact_ensemble_features, walk_forward_forecast
from circuit_reservoir import CircuitQRCConfig, CircuitReservoir
from backend import Backend
from metrics import summarise

OUT = Path(os.path.join(os.path.dirname(__file__), "..", "..", "results", "hardware", "ionq")); OUT.mkdir(exist_ok=True)


def ckpt_path(tag, npoints, shots, trotter, window, model="qr1"):
    return OUT / f"{tag}_{model}_run_np{npoints}_s{shots}_t{trotter}_w{window}.json"


def load_ckpt(path):
    if path.exists():
        d = json.load(open(path))
        # keys are stringified time-indices -> feature lists
        return {int(k): np.array(v) for k, v in d["features"].items()}
    return {}


def save_ckpt(path, feats_by_t, meta):
    d = {"meta": meta, "features": {str(t): v.tolist() for t, v in feats_by_t.items()}}
    tmp = path.with_suffix(".tmp")
    json.dump(d, open(tmp, "w"))
    tmp.replace(path)          # atomic write -> checkpoint never half-written


def one_point_with_retry(be, circuit, n, ionq_noise, retries=3, wait=10.0):
    """Submit a single circuit, retrying transient failures."""
    last = None
    for attempt in range(1, retries + 1):
        try:
            return be.features(circuit, n, ionq_noise=ionq_noise)
        except Exception as e:                       # noqa: BLE001 (want any transient)
            last = e
            print(f"    attempt {attempt}/{retries} failed: {type(e).__name__}: {e}")
            if attempt < retries:
                time.sleep(wait)
    print(f"    giving up on this point: {last}")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="ionq_sim", choices=["ionq_sim", "ionq_qpu", "aer_shots"])
    ap.add_argument("--npoints", type=int, default=8)
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--window", type=int, default=12)
    ap.add_argument("--trotter", type=int, default=16)
    ap.add_argument("--noise", default=None, help="IonQ noise model name, e.g. aria-1")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--no-reset", action="store_true", help="skip mid-circuit reset (required for IonQ QPU, which has no reset)")
    ap.add_argument("--ensemble", action="store_true", help="QR2: tau=10+tau=5 ensemble (2 circuits/point, features concatenated)")
    args = ap.parse_args()

    ds = load_dataset()
    X, y, min_train = ds["X"], ds["y"], ds["min_train"]
    tag = args.backend

    idx = list(range(len(X) - args.npoints, len(X)))    # most-recent months

    # QR1 = single reservoir (tau=10, seed=42); QR2 = ensemble (tau=10 s42 + tau=5 s43).
    # For the ensemble each point runs TWO circuits and the 8+8 features are concatenated.
    members = [(10.0, 42), (5.0, 43)] if args.ensemble else [(10.0, 42)]
    reservoirs = [CircuitReservoir(CircuitQRCConfig(n_input=3, n_hidden=5, tau=tau, seed=seed,
                                                    window=args.window, trotter_steps=args.trotter,
                                                    no_reset=args.no_reset))
                  for tau, seed in members]
    n_single = reservoirs[0].n
    n = n_single * len(members)
    # circuits[t] = list of member circuits for that point
    circuits = {t: [res.build_state_circuit(res.window_for(X, t)) for res in reservoirs] for t in idx}
    depth = circuits[idx[-1]][0].decompose().depth()
    model = "QR2 (ensemble)" if args.ensemble else "QR1 (single)"
    print(f"backend={tag} model={model} npoints={args.npoints} shots={args.shots} "
          f"trotter={args.trotter} circuit_depth~{depth} feat_dim={n}")

    model_tag = "qr2" if args.ensemble else "qr1"
    cpath = ckpt_path(tag, args.npoints, args.shots, args.trotter, args.window, model_tag)
    feats_by_t = load_ckpt(cpath)
    if feats_by_t:
        print(f"resuming from checkpoint: {len(feats_by_t)}/{args.npoints} points already done")

    be = Backend(tag, shots=args.shots, seed=0)
    meta = {"backend": tag, "model": "QR2" if args.ensemble else "QR1",
            "ensemble": bool(args.ensemble), "npoints": args.npoints, "shots": args.shots,
            "trotter_steps": args.trotter, "window": args.window,
            "circuit_depth": int(depth), "feat_dim": n,
            "test_months": [str(ds["idx"][t].date()) for t in idx]}

    t0 = time.time()
    for j, t in enumerate(idx):
        if t in feats_by_t:
            continue                                   # already have this point
        print(f"  point {j+1}/{len(idx)} (month {ds['idx'][t].date()}) ...", flush=True)
        member_feats = []
        for mc in circuits[t]:
            fm = one_point_with_retry(be, mc, n_single, args.noise, retries=args.retries)
            if fm is None:
                break
            member_feats.append(fm)
        if len(member_feats) == len(circuits[t]):      # all members succeeded
            feats_by_t[t] = np.concatenate(member_feats)
            save_ckpt(cpath, feats_by_t, meta)         # checkpoint after EACH point
    wall = time.time() - t0

    done = sorted(feats_by_t)
    missing = [t for t in idx if t not in feats_by_t]
    if missing:
        print(f"\nWARNING: {len(missing)} point(s) still missing "
              f"(months {[str(ds['idx'][t].date()) for t in missing]}).")
        print("Re-run the SAME command to retry just those points.")
    if not done:
        print("No points completed; nothing to summarise."); return

    # summary derived from whatever is in the checkpoint (partial or complete)
    exact = exact_ensemble_features(X) if args.ensemble else exact_features(X, tau=10.0, seed=42)
    y_te = y[min_train:]
    feats_mix = exact.copy()
    for t in done:
        feats_mix[t] = feats_by_t[t]
    m_hw = summarise(y_te, walk_forward_forecast(feats_mix, y, min_train))
    m_ex = summarise(y_te, walk_forward_forecast(exact, y, min_train))
    feat_gap = float(np.mean([np.mean(np.abs(feats_by_t[t] - exact[t])) for t in done]))

    out = {**meta, "points_completed": len(done), "points_missing": len(missing),
           "wall_s_this_run": wall, "mean_feature_gap_vs_exact": feat_gap,
           "RMSE_with_hw_points": m_hw["RMSE"], "RMSE_exact": m_ex["RMSE"]}
    json.dump(out, open(OUT / f"{tag}_{model_tag}_run_np{args.npoints}_s{args.shots}_t{args.trotter}_w{args.window}_summary.json", "w"), indent=2)
    print(f"\ncompleted {len(done)}/{args.npoints} points | wall(this run)={wall:.1f}s")
    print(f"mean feature gap vs exact={feat_gap:.3f}")
    print(f"RMSE (hw points blended)={m_hw['RMSE']:.5f} vs exact={m_ex['RMSE']:.5f}")
    print(f"wrote results/hardware/ionq/qpu_{tag}.json  (+ checkpoint {cpath.name})")


if __name__ == "__main__":
    main()
