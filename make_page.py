"""Put the ten steps, my labels, my reasons and the model's groups into docs/index.html.

    python make_page.py

Everything on the page comes from the files in this repository. My reasons are in labels/reasons.csv, one
sentence for each step. The page is a draft until all ten are there.
"""

import csv
import json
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


def main():
    data = collect()
    page = PAGE.read_text(encoding="utf-8")
    text = json.dumps(data, ensure_ascii=False, indent=1).replace("<", "\\u003c")
    start, end = '<script id="steps" type="application/json">', "</script>"
    new, count = re.subn(re.escape(start) + ".*?" + re.escape(end), lambda _: f"{start}\n{text}\n{end}", page, flags=re.S)
    assert count == 1
    PAGE.write_text(new, encoding="utf-8")
    missing = [step["title"] for step in data if not step["why"]]
    print(f"10 steps written. DRAFT: {len(missing)} reasons are missing in labels/reasons.csv" if missing else "10 steps written, every reason is there")


if __name__ == "__main__":
    main()
