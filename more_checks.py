"""Round two: could something other than the kind of mistake explain the scores? Run with: python more_checks.py

I thought of these checks after seeing the results, so they can weaken a result but not add a new one.
For each model, it prints the score of each of the four ways:

1. counting only pairs of steps from different problems, because some problems gave two mistakes
2. counting only pairs of steps at the same place in their solutions
3. from 20 other random starts, because the groups depend a little on where the program begins
4. against the second person's labels instead of mine, on the steps we both labelled
5. on steps 1 to 151 and on steps 152 to 326 separately, because most of the later labels were entered together

It also prints how far the wrong step leads the text with the second person's labels, and what kinds of
mistake are in each group made from the wrong step alone.
"""

import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from groups import GROUPS, LAST_PLACE, four_ways, group, rand_index, ranges
from label_300 import final_labels
from states import STEPS, spaces_file

MODELS = ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct")
FIRST_PART = 151  # steps 152 to 323 were entered together, as one list


def score_pairs(labels, groups, counted):
    """The adjusted Rand index over some of the pairs of steps. counted[i, j] says whether to use a pair."""
    labels, groups = np.asarray(labels), np.asarray(groups)
    i, j = np.triu_indices(len(labels), 1)
    use = np.asarray(counted)[i, j]
    same_label, same_group = (labels[i] == labels[j])[use], (groups[i] == groups[j])[use]
    by_chance = same_label.mean() * same_group.mean()
    return ((same_label & same_group).mean() - by_chance) / ((same_label.mean() + same_group.mean()) / 2 - by_chance)


def lead(labels, one, other, problems):
    """Return how far one way of grouping leads the other, and the 95% range from drawing whole problems."""
    (low, high), = ranges(labels, {"one": one, "other": other}, problems)[1].values()
    return rand_index(labels, one) - rand_index(labels, other), low, high


def main():
    everything = [json.loads(line) for line in STEPS.read_text(encoding="utf-8").split("\n") if line]
    saved, rows = final_labels(everything), [row for row in everything if row["wrong"] > 1]
    labels = np.array([saved[row["key"]]["label"] for row in rows])
    problems = np.array([row["key"].split("/")[0] for row in rows])
    early = np.array([number <= FIRST_PART for number, row in enumerate(everything, 1) if row["wrong"] > 1])
    place = np.minimum([row["wrong"] for row in rows], LAST_PLACE)
    texts = [row["steps"][row["wrong"] - 1] for row in rows]
    second = pd.read_csv(STEPS.parent.parent / "labels" / "second_labels.csv").set_index("key")["label"]
    both = np.array([row["key"] in second.index for row in rows])
    theirs = np.array([second.get(row["key"], "") for row in rows])
    print(f"{len(rows)} steps from {len(set(problems))} problems")
    print("my labels: " + ", ".join(f"{count} {name}" for name, count in pd.Series(labels).value_counts().items()))

    for model in MODELS:
        ways = four_ways(np.load(spaces_file(model)), texts)
        found = {way: group(vectors) for way, vectors in ways.items()}
        starts = {way: [rand_index(labels, KMeans(GROUPS, n_init=10, random_state=seed).fit_predict(vectors)) for seed in range(20)]
                  for way, vectors in ways.items()}
        table = pd.DataFrame({
            "as reported": {way: rand_index(labels, g) for way, g in found.items()},
            "different problems": {way: score_pairs(labels, g, problems[:, None] != problems) for way, g in found.items()},
            "same place": {way: score_pairs(labels, g, place[:, None] == place) for way, g in found.items()},
            "20 starts, average": {way: np.mean(s) for way, s in starts.items()},
            "lowest": {way: min(s) for way, s in starts.items()},
            "highest": {way: max(s) for way, s in starts.items()},
            f"second person, {both.sum()} steps": {way: rand_index(theirs[both], g[both]) for way, g in found.items()},
            "mine on those": {way: rand_index(labels[both], g[both]) for way, g in found.items()},
            f"steps 1 to {FIRST_PART}": {way: rand_index(labels[early], g[early]) for way, g in found.items()},
            f"steps {FIRST_PART + 1} to {len(everything)}": {way: rand_index(labels[~early], g[~early]) for way, g in found.items()},
        })
        print(f"\n{model}\n{table.round(2).to_string()}")
        gap, low, high = lead(theirs[both], found["A"][both], found["D"][both], problems[both])
        print(f"\nA minus D with the second person's labels: {round(gap, 2) + 0:.2f} ({low:.2f} to {high:.2f})")
        print("\nwhat is in the groups made from the wrong step alone\n" + pd.crosstab(pd.Series(found["A"], name="group"), pd.Series(labels, name="")).to_string())


if __name__ == "__main__":
    main()
