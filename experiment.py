"""Reproduce all held-out Wine certificates and replay every reported minimum."""
import argparse
from collections import Counter
import csv
from itertools import combinations, product
import json
from pathlib import Path
import platform
import sklearn
from sklearn.datasets import load_wine
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split
import numpy as np
from forest_slice import ForestSlice, guaranteed


def brute_test():
    rng = np.random.default_rng(2027)
    X = rng.integers(-4, 5, size=(120, 4)).astype(np.float32)
    y = (X[:, 0].astype(int) ^ X[:, 1].astype(int) ^ X[:, 2].astype(int)) % 3
    tested = 0
    for kind in [RandomForestClassifier, ExtraTreesClassifier]:
        for seed in range(3):
            forest = kind(n_estimators=6, max_depth=5, random_state=seed).fit(X, y)
            for features in [(0, 1), (3, 2)]:
                for bounds in [[(-3, 3), (-3, 3)], [(0, 0), (-2, 3)], [(0, 0), (1, 1)]]:
                    solver = ForestSlice(forest, features, bounds)
                    axes = []
                    for f, (lo, hi) in zip(features, bounds):
                        vals = {lo, hi}
                        for est in forest.estimators_:
                            for t in est.tree_.threshold[est.tree_.feature == f]:
                                center = np.float32(t)
                                vals.update(v for v in [np.nextafter(center, np.float32(-np.inf)), center,
                                            np.nextafter(center, np.float32(np.inf))] if lo <= v <= hi)
                        axes.append(sorted(vals))
                    for row in X[:3]:
                        grid = np.repeat(row[None, :], len(axes[0]) * len(axes[1]), axis=0)
                        grid[:, list(features)] = list(product(*axes))
                        scores = solver.winners(grid)
                        leader, margins = solver.analyze(row)
                        for m in margins:
                            assert m.minimum == int((scores[:, leader] - scores[:, m.rival]).min())
                            assert m.independent_lower_bound <= m.minimum
                            witness = row.copy()
                            witness[list(features)] = m.point
                            counts = solver.winners(witness[None, :])[0]
                            assert counts[leader] - counts[m.rival] == m.minimum
                        assert guaranteed(leader, margins) == np.all(scores.argmax(axis=1) == leader)
                        tested += 1
    print(f"{tested} exhaustive grid comparisons passed")


def wine(output):
    data = load_wine()
    X, y = data.data.astype(np.float32), data.target
    train, test = train_test_split(np.arange(len(y)), test_size=0.25, random_state=41, stratify=y)
    forest = RandomForestClassifier(n_estimators=31, max_depth=6, random_state=37, n_jobs=1).fit(X[train], y[train])
    rows = []
    first = None
    for f, g in combinations(range(X.shape[1]), 2):
        idx = [f, g]
        bounds = [(X[train, j].min(), X[train, j].max()) for j in idx]
        solver = ForestSlice(forest, idx, bounds)
        for i in test:
            leader, margins = solver.analyze(X[i])
            witnesses = np.repeat(X[i:i+1], len(margins), axis=0)
            witnesses[:, idx] = [m.point for m in margins]
            counts = solver.winners(witnesses)
            for m, c in zip(margins, counts):
                if c[leader] - c[m.rival] != m.minimum:
                    raise AssertionError("witness replay failed")
            cert = guaranteed(leader, margins)
            baseline = guaranteed(leader, margins, "independent_lower_bound")
            if baseline and not cert:
                raise AssertionError("invalid independent lower bound")
            if first is None and not cert:
                j = next(j for j, c in enumerate(counts) if c.argmax() != leader)
                first = dict(sample=int(i), features=[data.feature_names[q] for q in idx],
                             original_index=leader, winning_index=int(counts[j].argmax()),
                             replacement=margins[j].point, votes=counts[j].tolist())
            rows.append((int(i), f, g, leader, bool(cert), bool(baseline)))
    if output:
        with output.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["sample", "feature_x", "feature_y", "original_class_index", "certified", "independent_certified"])
            writer.writerows(rows)
    counts = Counter((r[4], r[5]) for r in rows)
    acc = sum(leader == y[i] for i, a, b, leader, *_ in rows if (a, b) == (0, 1))
    print(json.dumps(dict(dataset="sklearn Wine", sklearn=sklearn.__version__, numpy=np.__version__,
          python=platform.python_version(), train=len(train), held_out=len(test), correct=int(acc),
          cases=len(rows), independent_certified=counts[True, True], exact_certified=sum(r[4] for r in rows),
          exact_only=counts[True, False], witnessed_changes=counts[False, False],
          replayed_pairwise_minima=len(rows) * (len(forest.classes_) - 1), first_flip=first), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["test", "wine"])
    p.add_argument("--csv", type=Path, help="write one row per Wine sample and feature pair")
    args = p.parse_args()
    if args.mode == "test":
        brute_test()
    else:
        wine(args.csv)
