"""Checks for solutions.py. Run them with: pytest"""

import pandas as pd
import pytest

from solutions import is_correct, last_box, load_parts, mark, mixed_problems, save_part


def test_last_box():
    assert last_box(r"so \boxed{3}, no, \boxed{\frac{1}{2}}.") == r"\frac{1}{2}"
    assert last_box("no answer") is None
    assert last_box(r"cut off at \boxed{\frac{1}") is None


@pytest.mark.parametrize("answer, right", [
    ("0.5", r"\frac{1}{2}"), (r"\dfrac12", r"\frac{1}{2}"), ("x=5", "5"), ("10000", "10,000"),
    (r"(-\infty, 3]", r"(-\infty,3]"), ("Even", r"\text{Even}"), (r"\$32", "32"), ("50", r"50\%"),
    (r"\sqrt{12}", r"2\sqrt{3}"), (r"\left(3,4\right)", "(3,4)"), ("-1, 3", "3,-1"),
    ("(x+1)^2", "x^2+2x+1"), (r"5\text{ cm}", "5"), ("June 20", r"\text{June 20}"), (r"June \ 20", r"\text{June 20}"),
    (r"\text{June 20th}", r"\text{June 20}"), (r"\frac{1}{5} + \frac{3i}{5}", r"\frac{1}{5} + \frac{3}{5}i"),
    (r"z = \frac{i}{5}", r"\frac{i}{5}"), (r"4 \text{ and } -4", "-4, 4"),
])
def test_same_answer_written_differently(answer, right):
    assert is_correct(answer, right)


@pytest.mark.parametrize("answer, right", [
    ("32", "22"), ("(4,3)", "(3,4)"), ("[3,4]", "(3,4)"), ("Odd", r"\text{Even}"), ("x-1", "x+1"),
    ("0.33", r"\frac13"), ("3", "3,-1"), ("5", "-5"), ("", "5"), (None, "5"),
    (r"\pm\sqrt{3}", r"(-\sqrt{3}, \sqrt{3})"), (r"\text{June 19}", r"\text{June 20}"), ("20", r"\text{June 20}"),
    (r"-\frac{i}{5}", r"\frac{i}{5}"), (r"\frac{3i}{5}", r"\frac{3}{5}"),
])
def test_different_answers(answer, right):
    assert not is_correct(answer, right)


def test_saving_and_loading_keeps_every_try(tmp_path):
    first = [{"problem_id": "a", "try": 0, "solution": "one\u2028two\n\nthree é"}]
    save_part(first, tmp_path / "part_000.jsonl")
    save_part([{"problem_id": "b", "try": 0, "solution": "x"}], tmp_path / "part_001.jsonl")
    (tmp_path / "part_002.tmp").write_text('{"problem_id": "half-writ')  # a run that was stopped
    tries = load_parts(tmp_path)
    assert tries["problem_id"].tolist() == ["a", "b"]
    assert tries["solution"][0] == first[0]["solution"]


def test_marking_and_keeping_the_mixed_problems():
    problems = pd.DataFrame({"problem_id": ["a", "b", "c"], "answer": ["1", "2", "3"]})
    said = {"a": ["1", "1", "7", "8"], "b": ["2", "2", "2", "9"], "c": ["3", "3", "4", "cut off"]}
    tries = pd.DataFrame([
        {"problem_id": p, "try": i, "finished": answer != "cut off",
         "solution": answer if answer == "cut off" else f"\\boxed{{{answer}}}"}
        for p, answers in said.items() for i, answer in enumerate(answers)])
    marked = mark(tries, problems)
    assert marked.groupby("problem_id")["correct"].sum().to_dict() == {"a": 2, "b": 3, "c": 2}
    assert mixed_problems(marked) == ["a"]  # b has one wrong try, and so does c, as cut off isn't wrong
