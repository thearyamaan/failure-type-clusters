"""How often did the model get the 1,000 problems right? Run with: python count_tries.py

data/tries.csv says how each of the 16,000 tries ended: right, wrong, no answer, or cut off.
The solutions themselves are too big for GitHub. 03_generate.ipynb writes them again.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
TRIES = ROOT / "data" / "tries.csv"
MARKED = ROOT / "data" / "solutions" / "marked.csv"
USUALLY = 8  # of 16, the same as in wrong_step.py


def endings(marked):
    """Return one row for each try, without the solution."""
    how = np.select([marked["correct"], ~marked["finished"], marked["answer"] == ""], ["right", "cut off", "no answer"], "wrong")
    return marked[["problem_id", "try"]].assign(ended=how)


def count(tries):
    """Return the share of tries that were right, and the wrong answers on problems the model usually solves."""
    right = tries["ended"] == "right"
    usually = right.groupby(tries["problem_id"]).transform("sum") >= USUALLY
    return right.mean(), int((usually & (tries["ended"] == "wrong")).sum())


def main():
    if MARKED.exists():
        endings(pd.read_csv(MARKED, dtype={"answer": str}, keep_default_na=False)).to_csv(TRIES, index=False)
    tries = pd.read_csv(TRIES)
    share, wrong = count(tries)
    print(tries["ended"].value_counts().to_string())
    print(f"{share:.0%} of {len(tries):,} tries were right")
    print(f"{wrong:,} wrong answers on problems the model got right at least {USUALLY} times in 16")


if __name__ == "__main__":
    main()
