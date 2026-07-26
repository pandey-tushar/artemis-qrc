"""
Comprehensive, repeated, multi-scenario IBM hardware study for the Artemis QRC.

Goal: extensive, REPRODUCIBLE, concrete evidence -- not advantage. Every config
is run multiple times so results come with mean +/- std (the reproducibility
evidence), and hardware non-determinism is characterised rather than hidden.

Scenarios (each batched into one SamplerV2 job to queue once):
  A. DEPTH sweep w/ repeats   : Trotter p in {1,2,3}, R repeats, high shots.
  B. SHOT ladder w/ repeats   : shots in {200,500,1000,2000,4000}, R repeats.
  C. WINDOW sweep w/ repeats  : window in {2,3,4}, R repeats (deeper=noisier).
  D. REPEATABILITY test       : one fixed config, K back-to-back repeats
                                -> the core std-across-identical-runs number.

All reuse the same reservoir + readout as the rest of the repo. Results include
per-config mean and std of the feature-gap vs the noiseless reference, saved to
results/ibm/ibm_study_<backend>.json.

USAGE:
    python run_ibm_study.py --backend ibm_marrakesh --channel ibm_cloud
    python run_ibm_study.py --backend ibm_marrakesh --scenarios A,B,C,D --repeats 5
"""
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "..", "src", "artemis_qrc"))
import os, argparse, json, time
from pathlib import Path
import numpy as np

from pipeline import load_dataset
from circuit_reservoir import CircuitQRCConfig, CircuitReservoir
from backend import z_expectations_from_counts, Backend

OUT = Path(os.path.join(os.path.dirname(__file__), "..", "..", "results", "hardware", "ibm")); OUT.mkdir(exist_ok=True)


# QR1 -> single member; QR2 -> two members (tau=10 s42 + tau=5 s43). Set in main().
ENSEMBLE_MEMBERS = [(10.0, 42)]

def reservoirs(trotter, window):
    """Return the list of member reservoirs (1 for QR1, 2 for QR2)."""
    return [CircuitReservoir(CircuitQRCConfig(3, 5, tau, seed=seed,
                                              window=window, trotter_steps=trotter, no_reset=True))
            for tau, seed in ENSEMBLE_MEMBERS]

def reservoir(trotter, window):
    """First member (used for qubit count / single-member ops)."""
    return reservoirs(trotter, window)[0]


def counts_from_pub(pub):
    data = pub.data
    creg = list(data.__dict__.keys())[0] if hasattr(data, "__dict__") else "meas"
    if hasattr(data, creg):
        return getattr(data, creg).get_counts()
    return pub.join_data().get_counts()


def summ(gaps):
    a = np.array(gaps, float)
    return {"mean": round(float(a.mean()), 4), "std": round(float(a.std()), 4),
            "min": round(float(a.min()), 4), "max": round(float(a.max()), 4),
            "n": len(a), "all": [round(x, 4) for x in a]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="ibm_marrakesh")
    ap.add_argument("--channel", default="ibm_cloud")
    ap.add_argument("--scenarios", default="A,B,C,D")
    ap.add_argument("--repeats", type=int, default=5, help="repeats per config (A,C)")
    ap.add_argument("--shot-repeats", type=int, default=3, help="repeats per shot level (B)")
    ap.add_argument("--rep-k", type=int, default=10, help="repeatability-test runs (D)")
    ap.add_argument("--base-shots", type=int, default=1000, help="shots for A,C,D")
    ap.add_argument("--opt-level", type=int, default=3)
    # configurable sweep ranges (push these for a more thorough study)
    ap.add_argument("--depths", default="1,2,3", help="Trotter p values for A, comma-sep")
    ap.add_argument("--shots-list", default="200,500,1000,2000,4000", help="shot levels for B")
    ap.add_argument("--windows", default="2,3,4", help="window values for C")
    ap.add_argument("--ensemble", action="store_true", help="QR2: tau=10+tau=5 ensemble (2 circuits/config, features concatenated)")
    args = ap.parse_args()
    scen = set(args.scenarios.split(","))
    last_t = None
    global ENSEMBLE_MEMBERS
    ENSEMBLE_MEMBERS = [(10.0, 42), (5.0, 43)] if args.ensemble else [(10.0, 42)]
    n_members = len(ENSEMBLE_MEMBERS)
    P_LIST = [int(x) for x in args.depths.split(",")]
    SHOTS_LIST = [int(x) for x in args.shots_list.split(",")]
    W_LIST = [int(x) for x in args.windows.split(",")]

    from qiskit import transpile
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2, Batch

    service = QiskitRuntimeService(channel=args.channel)
    be_hw = (service.least_busy(operational=True, simulator=False)
             if args.backend == "least_busy" else service.backend(args.backend))
    bname = be_hw.name
    print(f"IBM backend: {bname} ({be_hw.num_qubits} qubits)")

    ds = load_dataset(); X = ds["X"]
    last_t = len(X) - 1
    n_single = reservoir(1, 2).n
    n = n_single * n_members       # concatenated feature dim
    be_exact = Backend("statevector")

    def exact_feats(trotter, window):
        # matched ensemble reference: concatenate each member's exact features
        blocks = [be_exact.features(r.build_state_circuit(r.window_for(X, last_t)), r.n)
                  for r in reservoirs(trotter, window)]
        return np.concatenate(blocks)

    # ---- assemble tagged circuits (each repeat is a distinct submission) ----
    specs = []   # (tag, trotter, window, shots)
    if "A" in scen:
        for p in P_LIST:
            for rep in range(args.repeats):
                specs.append((f"A:depth:p{p}:r{rep}", p, 2, args.base_shots))
    if "B" in scen:
        for sh in SHOTS_LIST:
            for rep in range(args.shot_repeats):
                specs.append((f"B:shots:{sh}:r{rep}", 1, 2, sh))
    if "C" in scen:
        for w in W_LIST:
            for rep in range(args.repeats):
                specs.append((f"C:window:w{w}:r{rep}", 1, w, args.base_shots))
    if "D" in scen:
        for rep in range(args.rep_k):
            specs.append((f"D:repeat:r{rep}", 1, 2, args.base_shots))

    # transpile once per (p,window) combo (circuit identical across repeats/shots)
    cache = {}
    def get_tqc(p, w):
        """List of transpiled member circuits for this (p,w) config."""
        key = (p, w)
        if key not in cache:
            circs = []
            for r in reservoirs(p, w):
                qc = r.build_state_circuit(r.window_for(X, last_t)).copy(); qc.measure_all()
                circs.append(transpile(qc, backend=be_hw, optimization_level=args.opt_level))
            cache[key] = circs
        return cache[key]

    print(f"submitting {len(specs)} circuits across scenarios {sorted(scen)} ...")
    depths = {}
    all_feats = {}
    t0 = time.time()

    # group by shots (SamplerV2 shots is per-run); batch same-shot circuits together
    from collections import defaultdict
    by_shots = defaultdict(list)
    for tag, p, w, sh in specs:
        by_shots[sh].append((tag, p, w))

    with Batch(backend=be_hw) as batch:
        sampler = SamplerV2(mode=batch)
        for sh, items in by_shots.items():
            # each config contributes n_members circuits; flatten, remembering owner tag
            flat_circs, owner = [], []   # owner[i] = index into items
            for j, (_, p, w) in enumerate(items):
                member_circs = get_tqc(p, w)
                depths[items[j][0]] = member_circs[0].depth()
                for mc in member_circs:
                    flat_circs.append(mc); owner.append(j)
            print(f"  batch: {len(flat_circs)} circuits ({len(items)} configs x {n_members} member(s)) @ {sh} shots ...", flush=True)
            job = sampler.run(flat_circs, shots=sh)
            print(f"    job {job.job_id()}")
            res = job.result()
            # gather each config's member features, then concatenate
            per_tag_members = {j: [] for j in range(len(items))}
            for i, pub in enumerate(res):
                per_tag_members[owner[i]].append(z_expectations_from_counts(counts_from_pub(pub), n_single))
            for j, (tag, p, w) in enumerate(items):
                all_feats[tag] = np.concatenate(per_tag_members[j])

    wall = time.time() - t0
    print(f"\nall {len(specs)} circuits done in {wall:.0f}s wall\n")

    # ---- analysis: gap vs noiseless exact for each config, aggregated over repeats ----
    exact_cache = {}
    def gap(tag, p, w):
        key = (p, w)
        if key not in exact_cache:
            exact_cache[key] = exact_feats(p, w)
        return float(np.mean(np.abs(all_feats[tag] - exact_cache[key])))

    report = {"backend": f"ibm:{bname}", "model": "QR2" if args.ensemble else "QR1",
              "ensemble": bool(args.ensemble), "feat_dim": n, "wall_s": round(wall, 1),
              "base_shots": args.base_shots, "repeats": args.repeats}

    if "A" in scen:
        rows = []
        for p in P_LIST:
            gaps = [gap(t, p, 2) for t in all_feats if t.startswith(f"A:depth:p{p}:")]
            d = next((depths[t] for t in depths if t.startswith(f"A:depth:p{p}:")), None)
            rows.append({"trotter_p": p, "transpiled_depth": int(d), **summ(gaps)})
        report["A_depth"] = rows

    if "B" in scen:
        rows = []
        for sh in SHOTS_LIST:
            gaps = [gap(t, 1, 2) for t in all_feats if t.startswith(f"B:shots:{sh}:")]
            rows.append({"shots": sh, **summ(gaps)})
        report["B_shots"] = rows

    if "C" in scen:
        rows = []
        for w in W_LIST:
            gaps = [gap(t, 1, w) for t in all_feats if t.startswith(f"C:window:w{w}:")]
            d = next((depths[t] for t in depths if t.startswith(f"C:window:w{w}:")), None)
            rows.append({"window": w, "transpiled_depth": int(d), **summ(gaps)})
        report["C_window"] = rows

    if "D" in scen:
        gaps = [gap(t, 1, 2) for t in all_feats if t.startswith("D:repeat:")]
        report["D_repeatability"] = summ(gaps)

    # unique, non-overwriting filenames: <backend>_<scenarios>_<UTC-timestamp>
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    scen_tag = "".join(sorted(scen))
    model_tag = "qr2" if args.ensemble else "qr1"
    stem = f"ibm_study_{bname}_{model_tag}_{scen_tag}_{run_id}"
    report["run_id"] = run_id
    report["scenarios"] = sorted(scen)
    summary_path = OUT / f"{stem}.json"
    feats_path = OUT / f"{stem}_features.json"
    # never overwrite: if a path somehow exists, suffix a counter
    _c = 1
    while summary_path.exists():
        summary_path = OUT / f"{stem}_{_c}.json"; feats_path = OUT / f"{stem}_{_c}_features.json"; _c += 1
    json.dump(report, open(summary_path, "w"), indent=2)
    json.dump({t: f.tolist() for t, f in all_feats.items()}, open(feats_path, "w"), indent=1)

    # also append a one-line index entry so all runs are catalogued in one place
    index_path = OUT / "ibm_study_index.jsonl"
    with open(index_path, "a") as ix:
        ix.write(json.dumps({"run_id": run_id, "backend": bname, "scenarios": sorted(scen),
                             "n_circuits": len(specs), "wall_s": round(wall, 1),
                             "file": summary_path.name}) + "\n")

    print("================ STUDY SUMMARY ================")
    print(json.dumps(report, indent=2))
    print(f"\nsaved (new file, nothing overwritten): results/ibm/{summary_path.name}")
    print(f"catalogued in: results/ibm/ibm_study_index.jsonl")


if __name__ == "__main__":
    main()
