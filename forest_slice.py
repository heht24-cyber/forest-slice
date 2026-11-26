"""Exact two-feature dropout certificates for hard-voting sklearn forests."""
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from math import inf
import numpy as np


class RangeMin:
    """Range add, global minimum and an index attaining it. Integers only."""
    def __init__(self, n):
        length = 1 << (n - 1).bit_length()
        self.length = length
        self.value = [0] * (2 * length)
        self.lazy = [0] * (2 * length)
        for i in range(n, length):
            self.value[length + i] = inf
        for i in reversed(range(1, length)):
            self.value[i] = min(self.value[2*i], self.value[2*i+1])

    def add(self, start, end, delta):
        def visit(node, left, right):
            if start <= left and right <= end:
                self.value[node] += delta
                self.lazy[node] += delta
                return
            mid = (left + right) // 2
            if start < mid:
                visit(2*node, left, mid)
            if end > mid:
                visit(2*node+1, mid, right)
            self.value[node] = self.lazy[node] + min(self.value[2*node], self.value[2*node+1])
        visit(1, 0, self.length)

    def argmin(self):
        node = 1
        while node < self.length:
            node *= 2
            if self.value[node + 1] < self.value[node]:
                node += 1
        return node - self.length


def right_start(threshold):
    """Smallest binary32 input strictly greater than the binary64 threshold."""
    value = np.float32(threshold)
    if float(value) <= threshold:
        value = np.nextafter(value, np.float32(np.inf))
    return float(value)


@dataclass(frozen=True)
class Margin:
    rival: int
    minimum: int
    independent_lower_bound: int
    point: tuple


class ForestSlice:
    """Compile a fitted single-output forest for a pair of closed binary32 intervals."""
    def __init__(self, forest, features, bounds):
        self.forest = forest
        self.features = tuple(features)
        if forest.n_outputs_ != 1 or len(self.features) != 2 or len(set(self.features)) != 2:
            raise ValueError("require a single output and two distinct features")
        if any(not isinstance(i, (int, np.integer)) or not 0 <= i < forest.n_features_in_ for i in self.features):
            raise ValueError("feature index out of range")
        intervals = np.asarray(bounds, dtype=np.float32)
        if intervals.shape != (2, 2) or not np.isfinite(intervals).all() or (intervals[:,0] > intervals[:,1]).any():
            raise ValueError("need two finite, nondecreasing binary32 intervals")
        self.trees = [e.tree_ for e in forest.estimators_]
        self.votes = [t.value[:, 0].argmax(axis=1) for t in self.trees]
        self.axis = []
        for feature, (low, high) in zip(self.features, intervals):
            starts = {float(low)}
            for tree in self.trees:
                for threshold in tree.threshold[tree.feature == feature]:
                    point = right_start(threshold)
                    if float(low) < point <= float(high):
                        starts.add(point)
            self.axis.append(sorted(starts))

    def winners(self, rows):
        rows = np.asarray(rows, dtype=np.float32)
        if rows.ndim != 2 or rows.shape[1] != self.forest.n_features_in_ or not np.isfinite(rows).all():
            raise ValueError("expected a finite sample matrix with the fitted feature count")
        counts = np.zeros((len(rows), len(self.forest.classes_)), dtype=int)
        for estimator, votes in zip(self.forest.estimators_, self.votes):
            counts[np.arange(len(rows)), votes[estimator.apply(rows)]] += 1
        return counts

    def _leaves(self, tree, votes, row):
        nx, ny = map(len, self.axis)
        stack = [(0, 0, nx, 0, ny)]
        while stack:
            node, x0, x1, y0, y1 = stack.pop()
            left, right = tree.children_left[node], tree.children_right[node]
            if left == right:
                yield (x0, x1, y0, y1, int(votes[node]))
                continue
            feature, threshold = tree.feature[node], tree.threshold[node]
            if feature == self.features[0]:
                cut = bisect_right(self.axis[0], threshold)
                if cut > x0:
                    stack.append((left, x0, min(cut, x1), y0, y1))
                if cut < x1:
                    stack.append((right, max(cut, x0), x1, y0, y1))
            elif feature == self.features[1]:
                cut = bisect_right(self.axis[1], threshold)
                if cut > y0:
                    stack.append((left, x0, x1, y0, min(cut, y1)))
                if cut < y1:
                    stack.append((right, x0, x1, max(cut, y0), y1))
            else:
                child = left if float(row[feature]) <= threshold else right
                stack.append((child, x0, x1, y0, y1))

    def analyze(self, row):
        row = np.asarray(row, dtype=np.float32)
        leader = int(self.winners(row[None, :])[0].argmax())
        leaves = [list(self._leaves(t, v, row)) for t, v in zip(self.trees, self.votes)]
        margins = []
        for rival in range(len(self.forest.classes_)):
            if rival == leader:
                continue
            events = defaultdict(list)
            events[0] = []
            lower = 0
            for rectangles in leaves:
                weakest = 1
                for x0, x1, y0, y1, vote in rectangles:
                    delta = int(vote == leader) - int(vote == rival)
                    weakest = min(weakest, delta)
                    if delta:
                        events[x0].append((y0, y1, delta))
                        events[x1].append((y0, y1, -delta))
                lower += weakest
            tree = RangeMin(len(self.axis[1]))
            best = inf
            for x, updates in sorted(events.items()):
                if x == len(self.axis[0]):
                    break
                for y0, y1, delta in updates:
                    tree.add(y0, y1, delta)
                if tree.value[1] < best:
                    best = tree.value[1]
                    point = (self.axis[0][x], self.axis[1][tree.argmin()])
            margins.append(Margin(rival, best, lower, point))
        return leader, margins


def guaranteed(leader, margins, field="minimum"):
    """Argmax chooses the class at the lowest index on a tie."""
    return all(getattr(m, field) >= int(m.rival < leader) for m in margins)
