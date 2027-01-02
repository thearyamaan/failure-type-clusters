import json
import re
from pathlib import Path

import numpy as np
import pytest

from groups import four_ways, group, rand_index
from label_300 import AGAIN, REDO, final_labels, load_labels
from make_page import PAGE, collect, collect_round_two
from more_checks import FIRST_PART, MODELS, lead
from states import STEPS, spaces_file

ROOT = Path(__file__).parent
README = (ROOT / "README.md").read_text(encoding="utf-8").replace("**", "").replace("−", "-")
SCORES = [json.loads((ROOT / "data" / f"scores_Qwen2.5-{size}-Instruct.json").read_text(encoding="utf-8")) for size in ("1.5B", "3B")]


@pytest.mark.parametrize("way", "ABCD")
def test_the_readmes_table_matches_the_saved_scores(way):
    row = next(line for line in README.split("\n") if line.startswith(f"| {way}. "))
    found = re.findall(r"(-?0\.\d\d) \((-?0\.\d\d) to (-?0\.\d\d)\)", row)
    wanted = [(f"{s['ways'][way]['score']:.2f}", *(f"{end:.2f}" for end in s["ways"][way]["range"])) for s in SCORES]
    assert found == wanted


def test_the_differences_in_the_text_match_too():
    for name in ("A - D", "A - B"):
        for scores in SCORES:
            gap = scores["differences"][name]
            ends = 3 if gap["range"][0] < 0.005 else 2  # 0.00 would look as if the range reached 0
            assert f"{gap['difference']:.2f} ({gap['range'][0]:.{ends}f} to {gap['range'][1]:.{ends}f})" in README


def test_how_many_groups_got_a_name():
    groups = {place: record["name"] for place, record in json.loads((ROOT / "data" / "names.json").read_text(encoding="utf-8")).items() if "random" not in place}
    names = [name for name in groups.values() if name]
    about_sums = sum(bool(re.search("calculation|arithmetic", name, re.I)) for name in names)
    assert f"gave {len(groups)} groups in the smaller model, and one was too small to test. That leaves {len(names)} names, and {about_sums} of them mention" in README
    assert len(groups) - len(names) == 1


def test_the_page_shows_what_is_in_the_files():
    page = PAGE.read_text(encoding="utf-8")
    for name, data in (("steps", collect()), ("round2", collect_round_two())):
        inside = re.search(f'<script id="{name}" type="application/json">(.*?)</script>', page, re.S).group(1)
        assert json.loads(inside) == data


def test_the_early_and_late_scores_and_the_lead_with_the_second_labels():
    everything = [json.loads(line) for line in STEPS.read_text(encoding="utf-8").split("\n") if line]
    saved, second = final_labels(everything), load_labels(ROOT / "labels" / "second_labels.csv")
    rows = [(number, row) for number, row in enumerate(everything, 1) if row["wrong"] > 1]
    labels = np.array([saved[row["key"]]["label"] for _, row in rows])
    early = np.array([number <= FIRST_PART for number, _ in rows])
    both = np.array([row["key"] in second for _, row in rows])
    theirs = np.array([second[row["key"]]["label"] for _, row in rows if row["key"] in second])
    problems = np.array([row["key"].split("/")[0] for _, row in rows])
    parts, leads = [], []
    for model in MODELS:
        ways = four_ways(np.load(spaces_file(model)), [row["steps"][row["wrong"] - 1] for _, row in rows])
        a, d = group(ways["A"]), group(ways["D"])
        parts.append(", then ".join(f"{rand_index(labels[part], a[part]):.2f} against {rand_index(labels[part], d[part]):.2f}" for part in (early, ~early)))
        leads.append([f"{round(number, 2) + 0:.2f}" for number in lead(theirs, a[both], d[both], problems[both])])
    assert f"{parts[0]} in the smaller model, and {parts[1]} in the larger one" in README
    assert f"on the {both.sum()} grouped steps" in README
    assert "a lead of {} ({} to {})".format(*leads[0]) in README
    assert "no lead ({}, from {} to {})".format(*leads[1]) in README


def test_which_labels_changed_the_next_day():
    order = [json.loads(line)["key"] for line in STEPS.read_text(encoding="utf-8").split("\n") if line]
    first, again, redo = load_labels(), load_labels(AGAIN), load_labels(REDO)
    changed = [key for key in again if again[key]["label"] != first[key]["label"]]
    early = [key for key in changed if order.index(key) < 113]
    assert (len(changed), len(early)) == (7, 6) and not set(early) & set(redo)


def test_round_ones_notebook_writes_its_results_into_round_one():
    page = (ROOT / "ROUND_ONE.md").read_text(encoding="utf-8")
    block = re.search("<!-- results:start -->\n(.*)\n<!-- results:end -->", page, re.S).group(1)
    last = json.loads((ROOT / "02_cluster.ipynb").read_text(encoding="utf-8"))["cells"][-1]
    assert "".join(last["outputs"][0]["text"]).strip() == block
    assert "ROUND_ONE.md" in "".join(last["source"]) and "README" not in "".join(last["source"])
    assert "results:start" not in README


@pytest.mark.parametrize("name", ["README.md", "ROUND_ONE.md"])
def test_every_link_inside_the_repository_leads_somewhere(name):
    def headings(path):
        return {re.sub(r"[^\w\- ]", "", line.lstrip("#").strip().lower()).replace(" ", "-")
                for line in path.read_text(encoding="utf-8").split("\n") if line.startswith("#")}
    links = re.findall(r"\]\((?!http)([^)#]*)#?([^)]*)\)", (ROOT / name).read_text(encoding="utf-8"))
    assert links
    for file, heading in links:
        assert (ROOT / (file or name)).exists(), file
        assert not heading or heading in headings(ROOT / (file or name)), heading
