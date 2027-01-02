"""How often do the second person and I name the same mistake? Run with: python check_labels.py answers.txt

answers.txt holds what the second person copied from the page, starting with LABELS. Prints Cohen's kappa:
0 for no more agreement than chance, 1 for full agreement. Then it scores our labels against each other
the way groups.py scores the groups. It only runs when I have labelled the same steps.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from groups import draws, rand_index
from label import DEFINITIONS
from label_100 import STEPS, read_answers
from label_300 import load_labels

ROOT = Path(__file__).parent
SAVED = ROOT / "labels" / "second_labels.csv"


def kappa(mine, theirs, times=2000, seed=42):
    """Return kappa and its 95% range, from drawing the steps again and again."""
    mine, theirs, rng = np.array(mine), np.array(theirs), np.random.default_rng(seed)
    drawn = [cohen_kappa_score(mine[i], theirs[i]) for i in rng.integers(0, len(mine), (times, len(mine)))]
    return cohen_kappa_score(mine, theirs), *np.nanquantile(drawn, [0.025, 0.975])


def match(mine, theirs, problems):
    """Return the adjusted Rand index of the two sets of labels and its 95% range, worked out as in groups.py."""
    drawn = [rand_index(mine, theirs, weights) for weights in draws(problems)]
    return rand_index(mine, theirs), *np.quantile(drawn, [0.025, 0.975])


def main(path):
    rows = [json.loads(line) for line in STEPS.read_text(encoding="utf-8").split("\n") if line]
    theirs = read_answers(Path(path).read_text(encoding="utf-8"), rows)
    mine = {key: row["label"] for key, row in load_labels().items()}
    left = [key for key in theirs if key not in mine]
    if left:
        sys.exit(f"Label your own copies of these steps first: {len(left)} are left.")
    pd.DataFrame({"key": list(theirs), "label": list(theirs.values())}).to_csv(SAVED, index=False)
    a, b = [mine[key] for key in theirs], list(theirs.values())
    score, low, high = kappa(a, b)
    print(f"{len(theirs)} steps, the same label on {np.mean(np.array(a) == np.array(b)):.0%}, kappa {score:.2f} ({low:.2f} to {high:.2f})")
    score, low, high = match(a, b, [key.split("/")[0] for key in theirs])
    print(f"scored like the groups, our labels match at {score:.2f} ({low:.2f} to {high:.2f})")
    names = list(DEFINITIONS)
    table = pd.crosstab(pd.Categorical(a, names), pd.Categorical(b, names), rownames=["mine"], colnames=["theirs"], dropna=False)
    print(table.to_string())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
