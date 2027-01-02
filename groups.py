"""Round two, steps 6 and 7: sort the mistakes into groups four ways, and score each way against the labels.

    python groups.py                               needs every label, and the file from states.py
    python groups.py Qwen/Qwen2.5-3B-Instruct      the same with the larger model's vectors

    A   the hidden state at the wrong step
    B   the change from the step before
    C   that change, minus the ordinary change at that place in correct solutions to the same problem
    D   the text of the step alone

These were fixed before any step was labelled: 6 groups, because there are 6 kinds of mistake, and the
third of the four layers (layer 21), because it scored highest in round one. The other layers and other
numbers of groups are printed as a check, not as the result.
"""

import json
import sys

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score

SEED = 42
GROUPS = 6
MAIN_LAYER = 2  # the third of the four saved layers
LAST_PLACE = 6  # steps 6, 7, 8 and so on count as one place


def text_vectors(texts):
    # The default pattern drops single digits and all symbols, which matter in maths
    words = TfidfVectorizer(token_pattern=r"(?u)\w+|[^\w\s]", min_df=2, sublinear_tf=True)
    counts = words.fit_transform(texts).toarray()
    return PCA(min(50, *counts.shape), random_state=SEED).fit_transform(counts)


def four_ways(spaces, texts, layer=MAIN_LAYER):
    """Return the four ways of looking at the same mistakes."""
    return {**{way: spaces[way][:, layer] for way in ("A", "B", "C")}, "D": text_vectors(texts)}


def group(vectors, count=GROUPS):
    return KMeans(count, n_init=10, random_state=SEED).fit_predict(vectors)


def rand_index(labels, groups, weights=None):
    """The adjusted Rand index: about 0 for chance, 1 for a perfect match.

    A weight of 2 means the step was drawn twice. The two copies are never compared with each other: they
    always agree, and counting them would push the score up.
    """
    a, b = (np.unique(x, return_inverse=True)[1] for x in (labels, groups))
    w = np.ones(len(a)) if weights is None else np.asarray(weights, dtype=float)
    table = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(table, (a, b), w)

    def pairs(totals):
        return ((totals ** 2).sum() - (w ** 2).sum()) / 2
    together, rows, columns = pairs(table), pairs(table.sum(axis=1)), pairs(table.sum(axis=0))
    by_chance = rows * columns / pairs(w.sum(keepdims=True))
    most = (rows + columns) / 2
    return (together - by_chance) / (most - by_chance) if most > by_chance else 0.0


def draws(problems, times=2000, seed=SEED):
    """Draw whole problems again and again, with repeats. Two mistakes on one problem aren't independent."""
    rng = np.random.default_rng(seed)
    names, which = np.unique(problems, return_inverse=True)
    for _ in range(times):
        yield np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names))[which]


def ranges(labels, grouped, problems, times=2000):
    """Return the 95% range of each score, and of the difference between each two scores."""
    kept = [{way: rand_index(labels, groups, weights) for way, groups in grouped.items()} for weights in draws(problems, times)]
    ways = list(grouped)

    def middle(values):
        return tuple(np.quantile(values, [0.025, 0.975]))
    scores = {way: middle([row[way] for row in kept]) for way in ways}
    gaps = {(one, other): middle([row[one] - row[other] for row in kept]) for i, one in enumerate(ways) for other in ways[i + 1:]}
    return scores, gaps


def by_chance(labels, groups, times=1000, seed=SEED):
    """Shuffle the labels 1,000 times. Return the average score, and the score 95% of the shuffles stay under."""
    rng = np.random.default_rng(seed)
    shuffled = [adjusted_rand_score(rng.permutation(labels), groups) for _ in range(times)]
    return np.mean(shuffled), np.quantile(shuffled, 0.95)


def main(name=None):
    from label_300 import final_labels, load_labels
    from solutions import MODEL_NAME
    from states import STEPS, spaces_file
    name = name or MODEL_NAME
    everything = [json.loads(line) for line in STEPS.read_text(encoding="utf-8").split("\n") if line]
    saved, first = final_labels(everything), load_labels()  # no groups are made before every label is in
    rows = [row for row in everything if row["wrong"] > 1]
    labels = np.array([saved[row["key"]]["label"] for row in rows])
    first = np.array([first[row["key"]]["label"] for row in rows])
    texts = [row["steps"][row["wrong"] - 1] for row in rows]
    problems = [row["key"].split("/")[0] for row in rows]
    place = np.minimum([row["wrong"] for row in rows], LAST_PLACE)
    spaces = np.load(spaces_file(name))
    assert spaces["keys"].tolist() == [row["key"] for row in rows], "these vectors belong to other steps"

    grouped = {way: group(vectors) for way, vectors in four_ways(spaces, texts).items()}
    scores, gaps = ranges(labels, grouped, problems)
    result = {"model": name, "steps": len(rows), "ways": {}, "differences": {}, "before the redo": {}, "other layers": {}, "other numbers of groups": {}}
    print(f"{len(rows)} steps, {name}\n\nway  score  95% range       shuffled labels: average, 95% under   match with the step's place")
    for way, groups in grouped.items():
        average, high = by_chance(labels, groups)
        result["ways"][way] = {"score": rand_index(labels, groups), "range": scores[way], "chance": [average, high],
                               "place": rand_index(place, groups), "sizes": np.bincount(groups).tolist()}
        r = result["ways"][way]
        print(f"{way}    {r['score']:5.2f}  {r['range'][0]:5.2f} to {r['range'][1]:4.2f}   {average:19.2f} {high:14.2f} {r['place']:24.2f}")
    print()
    for (one, other), (low, high) in gaps.items():
        gap = result["ways"][one]["score"] - result["ways"][other]["score"]
        result["differences"][f"{one} - {other}"] = {"difference": gap, "range": [low, high]}
        print(f"{one} - {other}: {gap:5.2f} ({low:.2f} to {high:.2f}) {'a real difference' if low > 0 or high < 0 else 'no clear difference'}")
    result["before the redo"] = {way: rand_index(first, groups) for way, groups in grouped.items()}
    print("\nwith my first answers in the last sitting, as a check\n  " + "  ".join(f"{way} {score:.2f}" for way, score in result["before the redo"].items()))
    for layer in range(spaces["A"].shape[1]):
        result["other layers"][layer] = {way: rand_index(labels, group(vectors)) for way, vectors in four_ways(spaces, texts, layer).items()}
    for count in range(3, 9):
        result["other numbers of groups"][count] = {way: rand_index(labels, group(vectors, count)) for way, vectors in four_ways(spaces, texts).items()}
    for title in ("other layers", "other numbers of groups"):
        print(f"\n{title}, as a check")
        for key, row in result[title].items():
            print(f"  {key}: " + "  ".join(f"{way} {score:.2f}" for way, score in row.items()))
    path = STEPS.parent / f"scores_{name.split('/')[1]}.json"
    path.write_text(json.dumps(result, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
