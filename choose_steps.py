"""Round two, step 4: collect the first wrong steps to label. Run with: python choose_steps.py

The second person's 100 come first, in the same order. After them come other settled solutions, in the
order the finder tested them, until 300 of the steps have a step before them. That order was already
random, and keeping it means that later answers only add steps at the end. A mistake in the very first step has
no step before it, so there is no change to look at: those stay in the second person's 100, where
they count for our agreement, but they can't be grouped.
"""

import csv
import json
from pathlib import Path

from solutions import SEED
from wrong_step import split_steps

ROOT = Path(__file__).parent
ANSWERS = ROOT / "data" / "finder_answers.csv"
SECOND = ROOT / "data" / "second_labeller.jsonl"
STEPS = ROOT / "data" / "first_wrong_steps.jsonl"
WITH_A_STEP_BEFORE = 300


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


def choose(second, settled, needed=WITH_A_STEP_BEFORE):
    """Return the steps to label. `settled` has every solution the finder found a first wrong step in."""
    chosen = list(second)
    taken = {row["key"] for row in second}
    others = [row for row in settled if row["key"] not in taken and row["wrong"] > 1]
    missing = needed - sum(row["wrong"] > 1 for row in second)
    return chosen + others[:missing]


def main():
    import pandas as pd
    from solutions import load_problems
    from wrong_step import choose_failed
    marked = pd.read_csv(ROOT / "data" / "solutions" / "marked.csv", dtype={"answer": str, "right_answer": str}, keep_default_na=False)
    jobs = {job["key"]: job for job in choose_failed(marked, load_problems(1000), SEED)}
    with open(ANSWERS, newline="", encoding="utf-8") as file:
        found = {row["key"]: int(row["step"]) for row in csv.DictReader(file) if row["step"]}
    settled = [{"key": key, "problem": jobs[key]["problem"], "right_answer": jobs[key]["right_answer"],
                "steps": split_steps(jobs[key]["failed"]), "wrong": step} for key, step in found.items()]
    rows = choose(load(SECOND), settled)
    STEPS.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(len(rows), "steps to label;", sum(row["wrong"] > 1 for row in rows), "of them have a step before")


if __name__ == "__main__":
    main()
