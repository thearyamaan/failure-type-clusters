import json
import re
from pathlib import Path

import pytest

from make_page import PAGE, collect, collect_round_two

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
            assert f"{gap['difference']:.2f} ({gap['range'][0]:.2f} to {gap['range'][1]:.2f})" in README


def test_the_page_shows_what_is_in_the_files():
    page = PAGE.read_text(encoding="utf-8")
    for name, data in (("steps", collect()), ("round2", collect_round_two())):
        inside = re.search(f'<script id="{name}" type="application/json">(.*?)</script>', page, re.S).group(1)
        assert json.loads(inside) == data
