"""Round two, step 3: find the first wrong step in each failed solution.

1. Compare: the first step with a result that no correct solution to the same problem has is
   the suspect. Starting from a correct solution to the same problem is the idea behind HPFA.
2. Restart: let the model start again from just before the suspect, 16 times, and from just
   after it. If it usually recovers from before and almost never from after, that step is where
   it went wrong. If not, the counts say whether to look earlier or later.
"""

import json
import re
import zlib
from pathlib import Path

from solutions import MAX_NEW_TOKENS, is_correct, last_box, write

RESTARTS = 16
USUALLY = 8       # at least this many of the 16 restarts end in the right answer
ALMOST_NEVER = 1  # at most this many do


def split_steps(solution):
    """Split a solution at its blank lines. Joining the steps gives back exactly the same text.

    A formula set on its own line belongs to the sentence that introduces it, so a paragraph
    that ends in a colon is joined to the next one, and one that is only a formula to the last.
    """
    steps = []
    for part in re.findall(r".*?(?:\n\s*\n|\Z)", solution, re.S):
        if not part:
            continue
        only_formula = re.fullmatch(r"\s*(?:\\\[.*\\\]|\$\$.*\$\$)[\s.,]*", part, re.S)
        if steps and (only_formula or steps[-1].rstrip().endswith(":") or not steps[-1].strip()):
            steps[-1] += part
        else:
            steps.append(part)
    return steps


def results(text):
    """Return what a text works out: whatever follows each equals sign, and the final answer."""
    text = re.sub(r"\\(?:left|right|,|;|!| |quad|qquad|displaystyle)(?![a-zA-Z])", "", text)
    text = text.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\$", "")
    cleaned = set()
    for start in re.finditer(r"=|\\implies|\\Rightarrow|\\approx|\\boxed\{", text):
        result = re.split(r"=|\n|\\\)|\\\]|\$|\\implies|\\Rightarrow|\\approx|\\text|\\\\|&|\\boxed", text[start.end():])[0]
        result = re.sub(r"\s+", "", result).strip(".,;:")
        depth = 0
        for place, mark in enumerate(result):  # stop at a bracket that was opened before the result
            depth += (mark in "({[") - (mark in ")}]")
            if depth < 0:
                result = result[:place]
                break
        if result:
            cleaned.add(result)
    return cleaned


def suspect(steps, correct):
    """Return the number of the first step with a result that no correct solution has.

    Steps count from 1. If every result is in some correct solution, the last step is returned.
    """
    known = set().union(*(results(solution) for solution in correct))
    for number, step in enumerate(steps, 1):
        if results(step) - known:
            return number
    return len(steps)


def first_wrong_step(failed, correct, right_from_start):
    """Find the first wrong step of a failed solution. Works as a conversation:

    it yields a list of how many steps to keep, and must be sent a list back with how many of
    the 16 restarts from each of those points were right. In the end it returns the answer.
    `find_all` does the talking. `right_from_start` is how many of the 16 first tries were right.
    """
    steps = split_steps(failed)
    counts = {0: right_from_start, len(steps): 0}  # the whole solution is known to end wrongly
    first_guess = guess = suspect(steps, correct)
    while True:
        wanted = [kept for kept in (guess - 1, guess) if kept not in counts]
        if wanted:
            counts.update(zip(wanted, (yield wanted)))
        good = max(kept for kept in counts if counts[kept] >= USUALLY)
        bad = min(kept for kept in counts if kept > good)
        if bad == good + 1:
            break
        guess = (good + bad + 1) // 2  # halfway between a good place to restart and a bad one
    return {"step": bad if counts[bad] <= ALMOST_NEVER else None, "suspect": first_guess, "steps": len(steps),
            "counts": {str(kept): counts[kept] for kept in sorted(counts)}}


def find_all(jobs, restart, saved_file):
    """Find the first wrong step for many failed solutions at once.

    `jobs` holds one dict for each solution, with key, problem, failed, correct and right_from_start.
    `restart(jobs, starts, save)` restarts the model 16 times from each start, and calls
    save(numbers, counts) after each batch, with how many were right. Every count goes straight
    into the file, so a run that stops can be started again and carries on.
    """
    saved_file = Path(saved_file)
    known = {}
    if saved_file.exists():
        for line in saved_file.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # the run stopped halfway through writing this line
            known[row["key"], row["kept"]] = row["right"]
        if not saved_file.read_text(encoding="utf-8").endswith("\n"):
            with open(saved_file, "a", encoding="utf-8") as file:
                file.write("\n")  # so that the next count starts on its own line
    talks = {job["key"]: first_wrong_step(job["failed"], job["correct"], job["right_from_start"]) for job in jobs}
    by_key = {job["key"]: job for job in jobs}
    waiting, answers = {}, {}

    def go_on(key, reply):
        try:
            waiting[key] = talks[key].send(reply)
        except StopIteration as end:
            waiting.pop(key, None)
            answers[key] = end.value

    for key in talks:
        go_on(key, None)
    while waiting:
        needed = [(key, kept) for key, places in waiting.items() for kept in places if (key, kept) not in known]
        starts = ["".join(split_steps(by_key[key]["failed"])[:kept]) for key, kept in needed]
        if needed:
            with open(saved_file, "a", encoding="utf-8") as file:
                def save(numbers, counts):
                    for number, right in zip(numbers, counts):
                        known[needed[number]] = right
                        key, kept = needed[number]
                        file.write(json.dumps({"key": key, "kept": kept, "right": right}) + "\n")
                    file.flush()
                restart([by_key[key] for key, _ in needed], starts, save)
        for key, places in list(waiting.items()):
            go_on(key, [known[key, kept] for kept in places])
    return answers


def restart_with(model, tokenizer, at_once=14, room=5600):
    """Return the `restart` function that `find_all` needs, using the real model.

    `room` is how many tokens of finished steps fit on the GPU together, 16 times over: long
    starts go in smaller batches. Lower it if memory runs out.
    """
    import torch

    def restart(jobs, starts, save):
        lengths = [len(tokenizer(start)["input_ids"]) for start in starts]
        order = sorted(range(len(starts)), key=lambda number: -lengths[number])  # similar lengths together
        while order:
            size = min(at_once, max(1, room // (lengths[order[0]] + 150)))  # 150 for the problem itself
            numbers, order = order[:size], order[size:]
            # The seed depends on what is restarted, so stopping and carrying on doesn't change it.
            torch.manual_seed(zlib.crc32((jobs[numbers[0]]["key"] + starts[numbers[0]]).encode()))
            written = write(model, tokenizer, [jobs[n]["problem"] for n in numbers], RESTARTS,
                            so_far=[starts[n] for n in numbers],
                            max_new_tokens=MAX_NEW_TOKENS - min(lengths[n] for n in numbers))
            counts = []
            for place, n in enumerate(numbers):
                tries = written[place * RESTARTS:(place + 1) * RESTARTS]
                answers = [last_box(starts[n] + text) or "" for text, _, finished in tries if finished]
                same = {answer: is_correct(answer, jobs[n]["right_answer"]) for answer in set(answers)}
                counts.append(sum(same[answer] for answer in answers))
            save(numbers, counts)
    return restart


def choose_failed(marked, problems, seed):
    """Return failed solutions to look at, in a random order, as jobs for `find_all`.

    The problem has to be one the model usually solves (at least 8 of 16), or the restart test
    couldn't tell a bad place from a hard problem. The solution has to end in a wrong answer.
    Every problem gives one solution before any problem gives a second.
    """
    marked = marked.sample(frac=1, random_state=seed)
    right = marked[marked["correct"]].groupby("problem_id")["solution"].apply(list)
    right = right[right.map(len) >= USUALLY]
    wrong = marked[marked["finished"] & (marked["answer"] != "") & ~marked["correct"] & marked["problem_id"].isin(right.index)]
    wrong = wrong.assign(turn=wrong.groupby("problem_id").cumcount()).sort_values("turn", kind="stable")
    text = problems.set_index("problem_id")["problem"]
    return [{"key": f"{row.problem_id}/{getattr(row, 'number')}", "problem": text[row.problem_id], "failed": row.solution,
             "correct": right[row.problem_id], "right_answer": row.right_answer,
             "right_from_start": len(right[row.problem_id]), "turn": row.turn}
            for row in wrong.rename(columns={"try": "number"}).itertuples()]
