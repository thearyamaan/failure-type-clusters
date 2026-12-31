"""Checks for wrong_step.py. Run them with: pytest"""

import json

import pandas as pd
import pytest

import wrong_step
from wrong_step import choose_failed, find_all, first_wrong_step, results, split_steps, suspect

FAILED = """To find the area, we need both sides:

\\[ w = 3 \\]

Then the length is twice the width, so \\( l = 2w = 6 \\).

The area is \\( 6 \\times 3 = 20 \\).

So the answer is \\( \\boxed{20} \\)."""
CORRECT = "The width is \\( w = 3 \\).\n\nThe length is \\( l = 6 \\).\n\nThe area is \\( 3 \\times 6 = 18 \\), so \\(\\boxed{18}\\)."


def test_steps_join_back_to_the_same_text():
    steps = split_steps(FAILED)
    assert "".join(steps) == FAILED
    assert len(steps) == 4  # the formula belongs to the sentence before it


def test_results():
    assert results(r"\[ x = 2 + 3 = 5. \] so \boxed{\dfrac{1}{2}}") == {"2+3", "5", r"\frac{1}{2}"}
    assert results(r"it takes \boxed{16} years to grow (36 feet = 432 inches).") == {"16", "432inches"}
    assert results("no maths here") == set()


def test_suspect_is_the_first_result_no_correct_solution_has():
    assert suspect(split_steps(FAILED), [CORRECT]) == 2  # "2w" isn't in the correct one, though it isn't wrong
    assert suspect(["Same: $x = 5$.\n\n", "The end."], ["$x = 5$"]) == 2  # nothing differs, so the last step


def talk(steps, wrong, before=14, after=0, right_from_start=12):
    """Have the conversation with a pretend model that always fails once `wrong` steps are kept."""
    failed = "".join(f"Step {n} gives $x = {n}$.\n\n" for n in range(1, steps + 1))
    conversation, asked = first_wrong_step(failed, ["$x = 1$"], right_from_start), 0
    try:
        wanted = next(conversation)
        while True:
            asked += len(wanted)
            wanted = conversation.send([after if kept >= wrong else before for kept in wanted])
    except StopIteration as end:
        return end.value, asked


@pytest.mark.parametrize("steps", [1, 2, 5, 12])
def test_finds_the_wrong_step_wherever_it_is(steps):
    for wrong in range(1, steps + 1):
        answer, asked = talk(steps, wrong)
        assert answer["step"] == wrong
        assert asked <= 8  # testing every place in a 12-step solution would take 11


def test_leaves_out_a_solution_that_goes_wrong_gradually():
    answer, _ = talk(6, 3, after=5)
    assert answer["step"] == 6 or answer["step"] is None


def jobs(count=5):
    return [{"key": f"p{n}", "problem": "?", "right_from_start": 12, "correct": ["$x = 1$"],
             "failed": "".join(f"Step {k} gives $x = {k}$.\n\n" for k in range(1, 9))} for n in range(count)]


def pretend(stop_after=None):
    """A pretend model: solution p0 goes wrong at step 1, p1 at step 2, and so on."""
    calls = []

    def restart(wanted, starts, save):
        for number, (job, start) in enumerate(zip(wanted, starts)):
            if stop_after is not None and len(calls) == stop_after:
                raise KeyboardInterrupt
            calls.append(job["key"])
            kept = len(split_steps(start)) if start else 0
            save([number], [0 if kept >= int(job["key"][1:]) + 1 else 15])
    return restart, calls


def test_find_all_carries_on_after_stopping(tmp_path):
    file = tmp_path / "restarts.jsonl"
    restart, calls = pretend()
    answers = find_all(jobs(), restart, tmp_path / "whole.jsonl")
    assert [answers[f"p{n}"]["step"] for n in range(5)] == [1, 2, 3, 4, 5]

    stopped, first_calls = pretend(stop_after=4)
    with pytest.raises(KeyboardInterrupt):
        find_all(jobs(), stopped, file)
    with open(file, "a") as f:
        f.write('{"key": "p4", "ke')  # stopped in the middle of a line
    rest, later_calls = pretend()
    assert find_all(jobs(), rest, file) == answers
    assert len(first_calls) + len(later_calls) == len(calls)  # nothing was run twice
    nothing, extra_calls = pretend()
    assert find_all(jobs(), nothing, file) == answers
    assert extra_calls == []  # and nothing was lost


def test_choose_failed():
    rows = []
    for problem, right, wrong, cut_off in (("easy", 14, 2, 0), ("hard", 3, 13, 0), ("cut", 15, 0, 1), ("fair", 8, 7, 1)):
        for number in range(16):
            correct, finished = number < right, number < right + wrong
            rows.append({"problem_id": problem, "try": number, "finished": finished, "correct": correct,
                         "answer": "1" if correct else "2" if finished else "", "right_answer": "1",
                         "solution": f"{problem} {number}"})
    chosen = choose_failed(pd.DataFrame(rows), pd.DataFrame({"problem_id": ["easy", "hard", "cut", "fair"], "problem": list("ehcf")}), 42)
    assert sorted(job["key"] for job in chosen) == sorted(["easy/14", "easy/15"] + [f"fair/{n}" for n in range(8, 15)])
    assert {job["key"][:4] for job in chosen[:2]} == {"easy", "fair"}  # one from each before any second one
    assert all(job["right_from_start"] == len(job["correct"]) for job in chosen)


def test_choices_are_saved_and_can_be_changed(tmp_path):
    from pick_step import load_choices, save_choice
    file = tmp_path / "labels" / "first_wrong_steps.csv"
    assert load_choices(file) == {}
    save_choice("a/1", 3, file)
    save_choice("b/2", 0, file)
    save_choice("a/1", 2, file)
    assert {key: row["step"] for key, row in load_choices(file).items()} == {"a/1": "2", "b/2": "0"}


def test_long_starts_go_in_smaller_batches(monkeypatch):
    sizes, saved = [], {}

    def write(model, tokenizer, problems, tries, so_far, max_new_tokens):
        sizes.append(len(problems))
        return [(r"so \\boxed{5}" if number < 9 else r"so \\boxed{6}", 5, True) for _ in problems for number in range(tries)]
    monkeypatch.setattr(wrong_step, "write", write)
    restart = wrong_step.restart_with(None, lambda text: {"input_ids": text.split()}, at_once=4, room=1000)
    starts = ["word " * count for count in (0, 900, 10, 300, 20, 30, 40)]
    restart([{"key": "k", "problem": "?", "right_answer": "5"}] * 7, starts, lambda numbers, counts: saved.update(zip(numbers, counts)))
    assert sizes == [1, 2, 4]  # the longest alone
    assert saved == {number: 9 for number in range(7)}
