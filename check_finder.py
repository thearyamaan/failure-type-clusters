"""How often does the finder choose the same first wrong step as me? Run with: python check_finder.py

I chose the first wrong step in 50 failed solutions with pick_step.py, before seeing any of the finder's
answers. The finder had to match at least 40 of them to be used.
"""

import csv
import json
from math import sqrt
from pathlib import Path

ROOT = Path(__file__).parent


def read(path):
    """Return {key: step} from a CSV file, leaving out the solutions where the finder settled on no step."""
    with open(ROOT / path, newline="", encoding="utf-8") as file:
        return {row["key"]: int(row["step"]) for row in csv.DictReader(file) if row["step"]}


def interval(hits, n, z=1.96):
    """Return the 95% range (Wilson) for a share of hits out of n."""
    share, extra = hits / n, z * z / n
    half = z * sqrt(share * (1 - share) / n + extra / (4 * n))
    return (share + extra / 2 - half) / (1 + extra), (share + extra / 2 + half) / (1 + extra)


def main():
    mine, finder = read("labels/first_wrong_steps.csv"), read("data/finder_answers.csv")
    with open(ROOT / "data" / "check_solutions.jsonl", encoding="utf-8") as file:
        length = {row["key"]: len(row["steps"]) for row in map(json.loads, file)}
    same = [mine[key] == finder[key] for key in mine]
    low, high = interval(sum(same), len(same))
    print(f"same step: {sum(same)} of {len(same)} ({low:.0%} to {high:.0%})")
    print(f"a step chosen at random would match about {sum(1 / length[key] for key in mine):.0f}")
    print("where we differ (mine, finder's, steps in the solution; 0 means I couldn't tell):")
    for key in mine:
        if mine[key] != finder[key]:
            print(f"  {key}: {mine[key]}, {finder[key]}, {length[key]}")


if __name__ == "__main__":
    main()
