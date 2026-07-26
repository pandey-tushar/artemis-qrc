"""
IBM Quantum QPU run for the Artemis QRC reservoir.

Separate from run_ionq.py: IBM hardware is accessed through Qiskit Runtime
(QiskitRuntimeService + SamplerV2), NOT the qBraid provider. This script builds
the SAME shallow reservoir circuit used for the IonQ attempt, transpiles it for
the target IBM backend (which routes the fully-connected Ising interactions onto
IBM's heavy-hex lattice, inserting SWAPs), submits it, and reads back the <Z_i>
features. Per-point checkpointing mirrors run_ionq.py so a dropped session never
loses a completed (paid/quota-consuming) point.

PREREQUISITES (one-time, in a notebook cell or python shell):
    from qiskit_ibm_runtime import QiskitRuntimeService
    QiskitRuntimeService.save_account(channel="ibm_quantum",
                                      token="YOUR_IBM_TOKEN", overwrite=True)
    # if channel="ibm_quantum" errors, try channel="ibm_cloud" or
    # "ibm_quantum_platform" (IBM is migrating channels in 2025-2026)

USAGE (start tiny -- IBM open plan has a small monthly quota):
    python run_ibm.py --backend least_busy --npoints 1 --shots 200 --trotter 1 --window 2 --no-reset
    python run_ibm.py --backend ibm_marrakesh --npoints 1 --shots 200 --trotter 1 --window 2 --no-reset

The checkpoint (results/hardware/ibm/ckpt_ibm_<backend>_...json) is the durable artifact.
Re-run the same command to resume missing points.
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "..", "src", "artemis_qrc"))
import os
import argparse, json, time
from pathlib import Path
import numpy as np

from pipeline import load_dataset, exact_features, exact_ensemble_features, walk_forward_forecast
from circuit_reservoir import CircuitQRCConfig, CircuitReservoir
from backend import z_expectations_from_counts
from metrics import summarise

OUT = Path(os.path.join(os.path.dirname(__file__), "..", "..", "results", "hardware", "ibm")); OUT.mkdir(exist_ok=True)


def ckpt_path(backend, npoints, shots, trotter, window):
    safe = backend.replace(":", "_")
    return OUT / f"{safe}_run_np{npoints}_s{shots}_t{trotter}_w{window}.json"


def load_ckpt(path):
    if path.exists():
        d = json.load(open(path))
        return {int(k): np.array(v) for k, v in d.get("features", {}).items()}, d.get("meta", {})
    return {}, {}


def save_ckpt(path, feats_by_t, meta):
    payload = {"meta": meta, "features": {str(t): v.tolist() for t, v in feats_by_t.items()}}
    tmp = path.with_suffix(".tmp")
    json.dump(payload, open(tmp, "w"), indent=1)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="least_busy",
                    help="IBM backend name (e.g. ibm_marrakesh) or 'least_busy'")
    ap.add_argument("--npoints", type=int, default=1)
    ap.add_argument("--shots", type=int, default=200)
    ap.add_argument("--window", type=int, default=2)
    ap.add_argument("--trotter", type=int, default=1)
    ap.add_argument("--no-reset", action="store_true",
                    help="skip mid-circuit reset (IBM dynamic-circuit reset is avoided)")
    ap.add_argument("--ensemble", action="store_true",
                    help="QR2: run the tau=10+tau=5 ensemble (2 circuits/point, features concatenated)")
    ap.add_argument("--channel", default="ibm_quantum",
                    help="Qiskit Runtime channel: ibm_quantum | ibm_cloud | ibm_quantum_platform")
    ap.add_argument("--opt-level", type=int, default=3, help="transpiler optimization level")
    args = ap.parse_args()

    # --- connect to IBM ---
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    try:
        service = QiskitRuntimeService(channel=args.channel)
    except Exception as e:
        print(f"Could not init QiskitRuntimeService on channel '{args.channel}': {e}")
        print("Try --channel ibm_cloud or --channel ibm_quantum_platform, and make sure")
        print("you ran QiskitRuntimeService.save_account(...) with your IBM token first.")
        return

    if args.backend == "least_busy":
        backend = service.least_busy(operational=True, simulator=False)
    else:
        backend = service.backend(args.backend)
    bname = backend.name
    print(f"IBM backend: {bname}  (qubits={backend.num_qubits})")

    # --- data + reservoir(s) ---
    ds = load_dataset()
    X, y, min_train = ds["X"], ds["y"], ds["min_train"]
    idx = list(range(len(X) - args.npoints, len(X)))

    # QR1 = single reservoir (tau=10, seed=42); QR2 = ensemble (tau=10 s42 + tau=5 s43).
    # For the ensemble, each forecast point submits TWO circuits (one per member) and
    # the 8+8 features are concatenated -> 16-dim feature vector, matching QR2 exactly.
    members = [(10.0, 42), (5.0, 43)] if args.ensemble else [(10.0, 42)]
    reservoirs = [CircuitReservoir(CircuitQRCConfig(n_input=3, n_hidden=5, tau=tau, seed=seed,
                                                    window=args.window, trotter_steps=args.trotter,
                                                    no_reset=args.no_reset))
                  for tau, seed in members]
    n_single = reservoirs[0].n           # 8 (per member)
    n = n_single * len(members)          # 16 for QR2, 8 for QR1

    # --- transpile each member-circuit per point (adds SWAP routing) ---
    from qiskit import transpile
    # circuits[t] = list of transpiled circuits, one per ensemble member
    circuits = {}
    for t in idx:
        member_circs = []
        for res in reservoirs:
            qc = res.build_state_circuit(res.window_for(X, t)).copy()
            qc.measure_all()
            member_circs.append(transpile(qc, backend=backend, optimization_level=args.opt_level))
        circuits[t] = member_circs
    depth0 = circuits[idx[0]][0].depth()
    model = "QR2 (ensemble)" if args.ensemble else "QR1 (single)"
    print(f"model={model} npoints={args.npoints} shots={args.shots} trotter={args.trotter} "
          f"window={args.window} no_reset={args.no_reset} | transpiled depth~{depth0} | feat_dim={n}")

    cpath = ckpt_path(bname, args.npoints, args.shots, args.trotter, args.window)
    feats_by_t, _ = load_ckpt(cpath)
    if feats_by_t:
        print(f"resuming: {len(feats_by_t)}/{args.npoints} points already done")

    meta = {"backend": f"ibm:{bname}", "model": "QR2" if args.ensemble else "QR1",
            "ensemble": bool(args.ensemble), "npoints": args.npoints, "shots": args.shots,
            "trotter_steps": args.trotter, "window": args.window, "no_reset": args.no_reset,
            "transpiled_depth": int(depth0), "feat_dim": n,
            "test_months": [str(ds["idx"][t]) for t in idx]}

    def counts_of(pub):
        data = pub.data
        creg = list(data.__dict__.keys())[0] if hasattr(data, "__dict__") else "meas"
        return getattr(data, creg).get_counts() if hasattr(data, creg) else pub.join_data().get_counts()

    sampler = SamplerV2(mode=backend)
    for t in idx:
        if t in feats_by_t:
            continue
        month = ds["idx"][t]
        print(f"  point (month {month}) submitting {len(circuits[t])} circuit(s) to {bname} ...", flush=True)
        t0 = time.time()
        try:
            # submit all ensemble members in one job (batched pubs), concatenate features
            job = sampler.run(circuits[t], shots=args.shots)
            print(f"    job id: {job.job_id()}  (queued; this can take a while)")
            result = job.result()
            member_feats = [z_expectations_from_counts(counts_of(result[i]), n_single)
                            for i in range(len(circuits[t]))]
            feats = np.concatenate(member_feats)     # 16-dim for QR2, 8-dim for QR1
            feats_by_t[t] = feats
            save_ckpt(cpath, feats_by_t, meta)
            print(f"    done in {time.time()-t0:.0f}s | feat_dim={len(feats)} <Z>={np.round(feats,3)}")
        except Exception as e:
            print(f"    FAILED: {type(e).__name__}: {e}")
            print("    (checkpoint preserved; re-run same command to retry this point)")

    if not feats_by_t:
        print("No points completed; nothing to summarise.")
        return

    # --- blend hardware points into the MATCHED exact reference, report ---
    # QR2 -> compare against exact_ensemble_features (16-dim); QR1 -> exact_features (8-dim)
    exact = exact_ensemble_features(X) if args.ensemble else exact_features(X)
    feats_mix = exact.copy()
    for t, f in feats_by_t.items():
        feats_mix[t] = f
    gap = float(np.mean([np.mean(np.abs(feats_by_t[t] - exact[t])) for t in feats_by_t]))
    m_hw = summarise(y[min_train:], walk_forward_forecast(feats_mix, y, min_train))
    m_ex = summarise(y[min_train:], walk_forward_forecast(exact, y, min_train))
    summary = {**meta, "points_completed": len(feats_by_t),
               "mean_feature_gap_vs_exact": round(gap, 3),
               "RMSE_with_hw_points": round(m_hw["RMSE"], 5),
               "RMSE_exact": round(m_ex["RMSE"], 5)}
    json.dump(summary, open(OUT / f"{bname}_run_np{args.npoints}_s{args.shots}_t{args.trotter}_w{args.window}_summary.json", "w"), indent=2)
    print(f"\nIBM {bname}: {len(feats_by_t)} pt(s) | gap vs exact={gap:.3f} | "
          f"blended RMSE={m_hw['RMSE']:.5f} vs exact {m_ex['RMSE']:.5f}")
    print(f"wrote checkpoint {cpath.name} and summary")


if __name__ == "__main__":
    main()
