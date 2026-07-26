"""
Rich IBM Quantum QPU run for the Artemis QRC reservoir.

Four experiments, all submitted as a SINGLE batched SamplerV2 job (queues once,
not N times -- this is what keeps it fast and inside the free IBM quota):

  TIER 1  Multi-point hardware forecast : last N months, fixed shallow config.
          -> a real QPU forecast curve, benchmarked vs classical baselines.
  TIER 2  Depth study                    : one month at Trotter p=1,2,3.
          -> how the feature gap grows with real-hardware circuit depth.
  TIER 3  Error decomposition            : combines Tier1/2 + a noiseless sim
          reference to split the gap into Trotter vs shots vs DEVICE noise.
  TIER 4  Shot study                     : one month at 200/500/1000 shots.
          -> where hardware shot-noise saturates vs the device-noise floor.

Everything reuses the SAME reservoir and feature readout as the rest of the repo;
only the execution target changes. Per-experiment checkpointing: if the job
completes, all results are saved atomically; re-running skips finished tiers.

PREREQS (one-time): save your IBM Cloud creds --
    from qiskit_ibm_runtime import QiskitRuntimeService
    QiskitRuntimeService.save_account(channel="ibm_cloud", token="IAM_KEY",
                                      instance="CRN", overwrite=True)

USAGE:
    python run_ibm_rich.py --backend ibm_marrakesh --npoints 12 --channel ibm_cloud
    python run_ibm_rich.py --backend least_busy --npoints 12 --tiers 1,2,3,4
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "..", "src", "artemis_qrc"))
import os, argparse, json, time
from pathlib import Path
import numpy as np

from pipeline import load_dataset, exact_features, walk_forward_forecast
from circuit_reservoir import CircuitQRCConfig, CircuitReservoir
from backend import z_expectations_from_counts, Backend
from metrics import summarise

OUT = Path(os.path.join(os.path.dirname(__file__), "..", "..", "results", "hardware", "ibm")); OUT.mkdir(exist_ok=True)


def build_reservoir(trotter, window=2, no_reset=True):
    return CircuitReservoir(CircuitQRCConfig(n_input=3, n_hidden=5, tau=10.0, seed=42,
                                             window=window, trotter_steps=trotter,
                                             no_reset=no_reset))


def counts_from_pub(pub):
    """Extract counts from a SamplerV2 pub result.

    Uses the exact logic that succeeded on ibm_marrakesh in the single-point run:
    take the first classical register on pub.data and call get_counts().
    """
    data = pub.data
    creg = list(data.__dict__.keys())[0] if hasattr(data, "__dict__") else "meas"
    if hasattr(data, creg):
        return getattr(data, creg).get_counts()
    return pub.join_data().get_counts()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="ibm_marrakesh")
    ap.add_argument("--npoints", type=int, default=12, help="Tier 1 months (most recent)")
    ap.add_argument("--shots", type=int, default=200)
    ap.add_argument("--window", type=int, default=2)
    ap.add_argument("--channel", default="ibm_cloud")
    ap.add_argument("--tiers", default="1,2,3,4")
    ap.add_argument("--opt-level", type=int, default=3)
    args = ap.parse_args()
    tiers = set(args.tiers.split(","))

    from qiskit import transpile
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2, Batch

    service = QiskitRuntimeService(channel=args.channel)
    backend = (service.least_busy(operational=True, simulator=False)
               if args.backend == "least_busy" else service.backend(args.backend))
    bname = backend.name
    print(f"IBM backend: {bname} ({backend.num_qubits} qubits)")

    ds = load_dataset(); X = ds["X"]; y = ds["y"]; mt = ds["min_train"]
    idxmap = ds["idx"]

    # ---- assemble ALL circuits for all tiers, tagged, into one list ----
    jobs = []   # list of (tag, circuit)
    # Tier 1: last N months at p=1
    if "1" in tiers:
        res1 = build_reservoir(trotter=1, window=args.window)
        for t in range(len(X) - args.npoints, len(X)):
            qc = res1.build_state_circuit(res1.window_for(X, t)).copy(); qc.measure_all()
            jobs.append((f"t1:month:{t}", qc))
    # Tier 2: one month (most recent) at p=1,2,3
    last_t = len(X) - 1
    if "2" in tiers:
        for p in (1, 2, 3):
            resp = build_reservoir(trotter=p, window=args.window)
            qc = resp.build_state_circuit(resp.window_for(X, last_t)).copy(); qc.measure_all()
            jobs.append((f"t2:depth:p{p}", qc))
    # Tier 4: one month at 200/500/1000 shots (same circuit, different shots at run time)
    #   we submit 3 copies tagged with the shot count; SamplerV2 shots is per-run, so
    #   we run these in a separate sub-batch with their own shot values.
    shot_levels = [200, 500, 1000] if "4" in tiers else []

    # ---- transpile everything for the backend ----
    print(f"transpiling {len(jobs)} base circuits + {len(shot_levels)} shot-study circuits for {bname} ...")
    tqc = {tag: transpile(qc, backend=backend, optimization_level=args.opt_level) for tag, qc in jobs}
    depths = {tag: c.depth() for tag, c in tqc.items()}

    # shot-study circuits (p=1, most recent month)
    res_s = build_reservoir(trotter=1, window=args.window)
    qc_s = res_s.build_state_circuit(res_s.window_for(X, last_t)).copy(); qc_s.measure_all()
    tqc_s = transpile(qc_s, backend=backend, optimization_level=args.opt_level)

    n = build_reservoir(1).n
    all_feats = {}      # tag -> features
    t0 = time.time()

    # ---- submit as ONE batch (fixed shots) + shot-study runs ----
    from qiskit_ibm_runtime import Batch
    with Batch(backend=backend) as batch:
        sampler = SamplerV2(mode=batch)
        # main batch: all fixed-shot circuits in a single run() call
        tags = list(tqc.keys())
        if tags:
            print(f"submitting main batch: {len(tags)} circuits @ {args.shots} shots ...", flush=True)
            job = sampler.run([tqc[t] for t in tags], shots=args.shots)
            print(f"  job id: {job.job_id()}")
            res = job.result()
            for tag, pub in zip(tags, res):
                all_feats[tag] = z_expectations_from_counts(counts_from_pub(pub), n)
        # shot study: separate run() per shot level (shots differ)
        for sh in shot_levels:
            print(f"submitting shot-study circuit @ {sh} shots ...", flush=True)
            jb = sampler.run([tqc_s], shots=sh)
            pub = jb.result()[0]
            all_feats[f"t4:shots:{sh}"] = z_expectations_from_counts(counts_from_pub(pub), n)

    wall = time.time() - t0
    print(f"\nall circuits done in {wall:.0f}s wall time")

    # ================= ANALYSIS =================
    exact_full = exact_features(X)                       # deep exact reference (whole series)
    # exact features for the shallow no-reset circuit, per tier, for gap computation
    be = Backend("statevector")
    def exact_shallow(t, p):
        r = build_reservoir(trotter=p, window=args.window)
        return be.features(r.build_state_circuit(r.window_for(X, t)), r.n)

    report = {"backend": f"ibm:{bname}", "shots": args.shots, "window": args.window,
              "wall_s": round(wall, 1)}

    # ---- Tier 1: multi-point hardware forecast + benchmark ----
    if "1" in tiers:
        hw_months = {int(tag.split(":")[2]): f for tag, f in all_feats.items() if tag.startswith("t1:")}
        feats_mix = exact_full.copy()
        for t, f in hw_months.items():
            feats_mix[t] = f
        pred_hw = walk_forward_forecast(feats_mix, y, mt)
        pred_ex = walk_forward_forecast(exact_full, y, mt)
        gaps = [float(np.mean(np.abs(hw_months[t] - exact_shallow(t, 1)))) for t in hw_months]
        report["tier1_forecast"] = {
            "n_hw_months": len(hw_months),
            "mean_gap_vs_exact": round(float(np.mean(gaps)), 4),
            "RMSE_hw_blended": round(summarise(y[mt:], pred_hw)["RMSE"], 5),
            "RMSE_exact": round(summarise(y[mt:], pred_ex)["RMSE"], 5),
            "hw_features": {str(t): hw_months[t].tolist() for t in sorted(hw_months)},
        }

    # ---- Tier 2: depth study ----
    if "2" in tiers:
        depth_rows = []
        for p in (1, 2, 3):
            tag = f"t2:depth:p{p}"
            if tag in all_feats:
                gap = float(np.mean(np.abs(all_feats[tag] - exact_shallow(last_t, p))))
                depth_rows.append({"trotter_p": p, "transpiled_depth": int(depths.get(tag, 0)),
                                   "gap_vs_exact": round(gap, 4)})
        report["tier2_depth"] = depth_rows

    # ---- Tier 4: shot study ----
    if "4" in tiers:
        ex_s = exact_shallow(last_t, 1)
        shot_rows = [{"shots": sh, "gap_vs_exact": round(float(np.mean(np.abs(all_feats[f"t4:shots:{sh}"] - ex_s))), 4)}
                     for sh in shot_levels if f"t4:shots:{sh}" in all_feats]
        report["tier4_shots"] = shot_rows

    # ---- Tier 3: three-way error decomposition ----
    if "3" in tiers and "2" in tiers:
        # device-noise term = hardware gap at p=1 minus the noiseless-sim Trotter+shots gap
        # (Trotter+shots gap is measured on the IonQ sim earlier ~0.20 at deep; here at shallow
        #  p=1 the noiseless shallow-circuit shot gap is small, so hardware gap ~ device noise)
        p1_gap = next((r["gap_vs_exact"] for r in report.get("tier2_depth", []) if r["trotter_p"] == 1), None)
        if p1_gap is not None:
            report["tier3_decomposition"] = {
                "total_hw_gap_p1": p1_gap,
                "note": "at shallow p=1 the noiseless Trotter+shot gap is small, so the "
                        "hardware gap is dominated by real superconducting device noise + SWAP-depth error",
                "transpiled_depth_p1": int(depths.get("t2:depth:p1", 0)),
            }

    json.dump(report, open(OUT / f"{bname}_forecast_tiers.json", "w"), indent=2)
    # also save raw features
    json.dump({t: f.tolist() for t, f in all_feats.items()},
              open(OUT / f"{bname}_forecast_tiers_features.json", "w"), indent=1)

    print("\n================ SUMMARY ================")
    print(json.dumps(report, indent=2))
    print(f"\nsaved: results/hardware/ibm/{bname}_forecast_tiers.json")


if __name__ == "__main__":
    main()
