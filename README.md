# Forest Slice

Can a forest keep its decision when two measurements disappear? Specify a finite interval for each missing measurement and keep the other features fixed. Forest Slice returns the exact worst vote margin against each competing class and two replacement values that attain it. When a decision can change, the witness can be replayed through the original fitted trees.

## What the Wine experiment found

A 31-tree hard-voting classifier trained on 133 UCI Wine observations correctly classified 44 of 45 held-out observations. For each held-out observation, the experiment removed each of the 78 feature pairs in turn and allowed each missing value to range independently between its training minimum and maximum.

| Result on 3,510 sample/pair combinations | Count |
|---|---:|
| Decision provably unchanged by the joint calculation | 2,823 |
| Decision provably unchanged by summing independent per-tree bounds | 2,647 |
| Additional unchanged decisions resolved by the joint calculation | 176 |
| Decisions with a replayed change of winner | 687 |

For sample 141 the original class index was 2. Replacing alcohol and malic acid with the binary32 representations of 11.03 and 0.74 gave votes [4, 15, 12], so class 1 won. Removing alcohol and proline together allowed a change on 30 of the 45 held-out samples. The intervals describe possible numerical completions. They assign no probability to a completion or to a measurement failure.

## Reproduce

~~~sh
python -m pip install numpy==2.3.5 scikit-learn==1.8.0
python experiment.py test
python experiment.py wine --csv cases.csv
~~~

The experiment emits the summary to stdout and can write a per-case CSV. The reference [wine.json](wine.json) was produced on Python 3.12.14. Each of the 7,020 reported pairwise minima was replayed through scikit-learn's tree traversal. A separate regression suite exhaustively checks small threshold grids on random forests and extremely randomized trees, including one-point domains, threshold neighbors, and an even number of voters. The reference CSV uses the standard Python CSV writer's CRLF endings and has SHA-256 `4619ae0af9afd292aa4860974259c32b322f8059e4946f81f80b430d95002903`.

## Use a fitted forest

~~~python
from forest_slice import ForestSlice, guaranteed

solver = ForestSlice(forest, features=(0, 1), bounds=[(11.03, 14.83), (0.74, 5.80)])
leader, margins = solver.analyze(row)
print(forest.classes_[leader], guaranteed(leader, margins))
for m in margins:
    print(forest.classes_[m.rival], m.minimum, m.point)
~~~

The model uses one vote per tree for its most likely leaf class. Ties go to the first index in the fitted class order. This differs from probability averaging in scikit-learn's forest predict method when leaves are impure. Every feature value must be finite. Bounds are closed and converted to binary32, matching the fitted trees' input precision. The original prediction is evaluated on the supplied row, including when that row falls outside a specified completion interval.

## Why the bound is attained

Conditioning a tree on the known features reduces each reachable leaf to one rectangle in the two missing coordinates. Along a split axis the first value routed right is the smallest binary32 value strictly greater than the stored threshold. This defines a finite set of cells on which every tree vote is constant, including exactly representable boundary cases.

For one competitor, paint each leaf rectangle with +1 for an original-class vote, −1 for a competitor vote, and zero otherwise. A vertical sweep enters and leaves rectangles at their x-boundaries. A range-add segment tree over y maintains the minimum total vote difference and an index attaining it. Process all events at the same x before reading the minimum. The lowest value across slabs is the exact pairwise margin, and the two cell representatives are a witness. The first-index tie rule determines whether a zero margin changes the winner.

After extracting R reachable rectangles and building the axes, each competitor needs O(R log R + R log Y + Y) time and O(R + Y) memory for Y compressed y cells. Axis construction scans the fitted trees once per feature pair. Runtime depends on the number of reachable leaves. The implementation targets two missing numeric features and hard plurality voting.

Tree-ensemble verification is an established field. This project specializes the problem to a two-dimensional missing-data slice and tests its geometric solver against exhaustive enumeration and real tree predictions. See [Chen et al., NeurIPS 2019](https://papers.neurips.cc/paper_files/paper/2019/hash/cd9508fdaa5c1390e9cc329001cf1459-Abstract.html), [Devos et al., ICML 2021](https://proceedings.mlr.press/v139/devos21a.html), and the [UCI Wine dataset](https://archive.ics.uci.edu/dataset/109/wine).
