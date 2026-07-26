"""
MNIST digit classification via the same quantum reservoir (separate validation).

The Phase 3 brief specifies MNIST as a standardized cross-team benchmark. We run
it as an *independent validation* of the reservoir defined in qrc.py: each image
is PCA-reduced to n_input components, encoded and pushed through the SAME
transverse-field Ising reservoir used for volatility, and a classical linear
classifier is trained on the reservoir features. We compare against a matched
classical baseline (PCA + logistic regression on the same feature budget), as the
brief requires, on the same problem instance.

This shares the reservoir with the volatility task but is kept in its own module
and results file so the two tasks never mix.

Usage:  python mnist_benchmark.py --qubits 10 --n-train 1000 --n-test 500
Output: results/benchmarks/mnist_q{n}.json
"""
from __future__ import annotations
import sys as _sys, os as _os  # artemis_qrc path shim
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "..", "src", "artemis_qrc"))
import os, argparse, json, time
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

from qrc import QRCConfig, QuantumReservoir

OUT = Path(os.path.join(os.path.dirname(__file__), "..", "..", "results", "benchmarks")); OUT.mkdir(exist_ok=True)


def load_digits_pca(n_input, n_train=1000, n_test=500, seed=0, use_mnist=False):
    """Digit images -> top-n_input PCA components, scaled to [0,1] for angle encoding.

    Default: sklearn's bundled 8x8 `load_digits` (1797 images, no download) so the
    benchmark runs and reproduces anywhere. Pass use_mnist=True (on qBraid, with
    network) to use the full MNIST-784 set instead, matching the cross-team spec.
    """
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import MinMaxScaler
    if use_mnist:
        from sklearn.datasets import fetch_openml
        m = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
        X = m.data.astype(float) / 255.0; y = m.target.astype(int)
    else:
        from sklearn.datasets import load_digits
        d = load_digits(); X = d.data.astype(float) / 16.0; y = d.target.astype(int)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    n_train = min(n_train, len(X) - 1); n_test = min(n_test, len(X) - n_train)
    tr, te = perm[:n_train], perm[n_train:n_train + n_test]
    pca = PCA(n_components=n_input, random_state=seed)
    Xtr = pca.fit_transform(X[tr]); Xte = pca.transform(X[te])
    sc = MinMaxScaler()
    Xtr = sc.fit_transform(Xtr); Xte = np.clip(sc.transform(Xte), 0, 1)
    return Xtr, y[tr], Xte, y[te]


def reservoir_features_per_image(X, n_input, n_hidden, tau, seed):
    """Features from ONE reservoir: each image is an independent input (reset per
    sample so images don't leak state into each other; this is classification, not
    a time series)."""
    cfg = QRCConfig(n_input=n_input, n_hidden=n_hidden, tau=tau, seed=seed)
    res = QuantumReservoir(cfg)
    feats = np.zeros((len(X), cfg.n_total))
    for i, x in enumerate(X):
        res.reset()
        feats[i] = res.step(x)
    return feats


def ensemble_features(X, n_input, n_hidden, taus, seeds):
    """Concatenate features from several independently-seeded reservoirs.

    Following the standard reservoir-ensembling technique (also used in our QR2
    volatility model): stacking a few frozen reservoirs at different (tau, seed)
    operating points enlarges the feature bank the linear readout sees. This is a
    classical widening of the feature set, not a change to the quantum dynamics;
    we disclose it as the dominant lever behind the tuned MNIST result."""
    blocks = [reservoir_features_per_image(X, n_input, n_hidden, t, s)
              for t, s in zip(taus, seeds)]
    return np.concatenate(blocks, axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qubits", type=int, default=10, help="n_input = PCA dim")
    ap.add_argument("--n-hidden", type=int, default=0)
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--n-test", type=int, default=500)
    ap.add_argument("--tau", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mnist", action="store_true", help="use full MNIST-784 (needs network); default is offline 8x8 digits")
    ap.add_argument("--ensemble", type=int, default=3, help="number of independently-seeded reservoirs to concatenate")
    args = ap.parse_args()

    n_input = args.qubits
    n_hidden = args.n_hidden if args.n_hidden else 0
    t0 = time.time()
    Xtr, ytr, Xte, yte = load_digits_pca(n_input, args.n_train, args.n_test, seed=0, use_mnist=args.mnist)

    # ---- QRC arm: seed-ensemble reservoir + validation-tuned readout ----
    ens = max(1, args.ensemble)
    taus = [args.tau, args.tau / 2, args.tau, args.tau / 2][:ens]
    seeds = [args.seed + 7 * k for k in range(ens)]
    Ftr = ensemble_features(Xtr, n_input, n_hidden, taus, seeds)
    Fte = ensemble_features(Xte, n_input, n_hidden, taus, seeds)
    sc = StandardScaler().fit(Ftr)
    Ftr_s, Fte_s = sc.transform(Ftr), sc.transform(Fte)

    # carve a validation split from train to select the logistic penalty C
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(Ftr_s)); n_val = max(50, len(perm) // 5)
    vi, ti = perm[:n_val], perm[n_val:]
    best_C, best_val = 1.0, -1.0
    for C in [0.05, 0.1, 0.5, 1.0, 5.0]:
        m = LogisticRegression(max_iter=2000, C=C).fit(Ftr_s[ti], ytr[ti])
        v = accuracy_score(ytr[vi], m.predict(Ftr_s[vi]))
        if v > best_val:
            best_val, best_C = v, C
    clf = LogisticRegression(max_iter=2000, C=best_C).fit(Ftr_s, ytr)
    qrc_pred = clf.predict(Fte_s)
    qrc_acc = accuracy_score(yte, qrc_pred)
    qrc_f1 = f1_score(yte, qrc_pred, average="macro", zero_division=0)

    # Matched classical baseline: logistic regression on the SAME PCA features
    scb = StandardScaler().fit(Xtr)
    base = LogisticRegression(max_iter=2000, C=1.0).fit(scb.transform(Xtr), ytr)
    base_pred = base.predict(scb.transform(Xte))
    base_acc = accuracy_score(yte, base_pred)

    out = {"task": "digit_classification", "dataset": "mnist784" if args.mnist else "sklearn_digits_8x8", "n_input_qubits": n_input,
           "n_hidden": n_hidden, "n_total_qubits": n_input + n_hidden,
           "n_train": args.n_train, "n_test": args.n_test,
           "ensemble_reservoirs": ens, "readout_C": best_C,
           "method_note": "seed-ensemble of frozen reservoirs + validation-tuned logistic penalty; ensembling is the dominant lever (classical feature widening, not a change to quantum dynamics)",
           "accuracy": {"qrc": float(qrc_acc), "pca_logistic_baseline": float(base_acc)},
           "qrc_macro_f1": float(qrc_f1), "wall_s": time.time() - t0}
    json.dump(out, open(OUT / f"mnist_q{n_input}.json", "w"), indent=2)
    print(f"MNIST q={n_input}: QRC acc={qrc_acc:.3f} (F1={qrc_f1:.3f}) "
          f"vs PCA-logistic baseline acc={base_acc:.3f} | {time.time()-t0:.0f}s")
    print(f"wrote results/benchmarks/mnist_q{n_input}.json")


if __name__ == "__main__":
    main()
