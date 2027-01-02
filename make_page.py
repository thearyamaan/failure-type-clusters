"""Put the ten steps, my labels, my reasons, the model's groups and round two's results into docs/index.html.

    python make_page.py

Everything on the page comes from the files in this repository. My reasons are in labels/reasons.csv, one
sentence for each step. The page is a draft until all ten are there.
"""

import csv
import json
import random
import re
from pathlib import Path

from maths_text import tidy

ROOT = Path(__file__).parent
PAGE = ROOT / "docs" / "index.html"
TITLES = {  # the ten steps, in the order of the page
    "gsm8k-110-step4": "Verna’s change",
    "gsm8k-63-step2": "Alicia’s skirt",
    "math-783-step0": "A square root",
    "gsm8k-24-step1": "Gerald’s week",
    "math-274-step2": "Remainders",
    "math-363-step2": "The other integer",
    "gsm8k-78-step1": "Mike’s points",
    "math-7-step2": "Two circles",
    "gsm8k-132-step1": "The concert",
    "math-26-step0": "Eight books",
}


def read(path, key="step_id"):
    with open(ROOT / path, newline="", encoding="utf-8") as file:
        return {row[key]: row for row in csv.DictReader(file)}


def collect():
    """Return what the page shows about each of the ten steps."""
    steps, labels = read("data/steps.csv"), read("labels/reviewed_labels.csv")
    groups, reasons = read("labels/round1_groups.csv"), read("labels/reasons.csv")
    # Only the MATH problems write maths between dollar signs. In the word problems a dollar sign is money.
    return [{"id": key, "title": title, "problem": tidy(steps[key]["problem"], problem=key.startswith("math")),
             "before": tidy(steps[key]["previous_steps"]), "step": tidy(steps[key]["step_text"]), "writer": steps[key]["generator"],
             "label": labels[key]["final_label"], "group": groups[key]["group"], "why": reasons[key]["why"].strip()}
            for key, title in TITLES.items()]


WAYS = {"A": ("The wrong step", "What is inside the model as it reads the step"),
        "B": ("The change", "The same, minus the step before"),
        "C": ("The unusual change", "That change, minus the usual one in correct solutions"),
        "D": ("The words", "The text of the step, with no model")}
SHOWN, OTHERS = 3, (4, 2, 5)  # the group the page shows, and the groups the other three names belong to
SHORT = 260  # characters


def collect_round_two():
    """Return round two's results, and five steps from one of the groups with four names to choose from."""
    import numpy as np
    from groups import SEED, four_ways, group
    from label_300 import AGAIN, final_labels, load_labels
    from solutions import MODEL_NAME
    from states import STEPS, spaces_file
    everything = [json.loads(line) for line in STEPS.read_text(encoding="utf-8").split("\n") if line]
    labels, again, first = final_labels(everything), load_labels(AGAIN), load_labels()
    second = read("labels/second_labels.csv", "key")
    rows = [row for row in everything if row["wrong"] > 1]
    texts = [row["steps"][row["wrong"] - 1].strip() for row in rows]
    groups = group(four_ways(np.load(spaces_file(MODEL_NAME)), [row["steps"][row["wrong"] - 1] for row in rows])["A"])
    scores = json.loads((ROOT / "data" / "scores_Qwen2.5-1.5B-Instruct.json").read_text(encoding="utf-8"))
    names = json.loads((ROOT / "data" / "names.json").read_text(encoding="utf-8"))
    assert all(names[f"A/{which}"]["size"] == (groups == which).sum() for which in range(6)), "the names belong to other groups"
    five = random.Random(SEED).sample([i for i, text in enumerate(texts) if groups[i] == SHOWN and len(text) <= SHORT], 5)
    right = {kind: np.mean([np.mean(record["right"]) for place, record in names.items() if record["name"] and ("random" in place) == (kind == "random")])
             for kind in ("real", "random")}
    return {"ways": [{"key": way, "name": name, "meaning": meaning, "score": round(scores["ways"][way]["score"], 6),
                      "range": [round(end, 6) for end in scores["ways"][way]["range"]]} for way, (name, meaning) in WAYS.items()],
            "gap": {key: np.round(value, 6).tolist() for key, value in scores["differences"]["A - D"].items()},
            "second": {"same": sum(row["label"] == labels[key]["label"] for key, row in second.items()), "of": len(second)},
            "again": {"same": sum(row["label"] == first[key]["label"] for key, row in again.items()), "of": len(again)},
            "group": {"name": names[f"A/{SHOWN}"]["name"], "names": sorted(names[f"A/{which}"]["name"] for which in (SHOWN, *OTHERS)),
                      "steps": [{"key": rows[i]["key"], "step": tidy(texts[i]).replace("**", ""), "label": labels[rows[i]["key"]]["label"]} for i in five]},
            "judge": {kind: round(float(share), 6) for kind, share in right.items()}}


def put(page, name, data):
    """Replace what is in the page's <script> with this name."""
    text = json.dumps(data, ensure_ascii=False, indent=1).replace("<", "\\u003c")
    start, end = f'<script id="{name}" type="application/json">', "</script>"
    new, count = re.subn(re.escape(start) + ".*?" + re.escape(end), lambda _: f"{start}\n{text}\n{end}", page, flags=re.S)
    assert count == 1
    return new


def main():
    data = collect()
    page = put(PAGE.read_text(encoding="utf-8"), "steps", data)
    PAGE.write_text(put(page, "round2", collect_round_two()), encoding="utf-8")
    missing = [step["title"] for step in data if not step["why"]]
    print(f"10 steps written. DRAFT: {len(missing)} reasons are missing in labels/reasons.csv" if missing else "10 steps written, every reason is there")


if __name__ == "__main__":
    main()
