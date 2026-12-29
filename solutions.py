"""Round two, step 1: the model solves algebra problems itself, and its answers are marked."""

import json
from pathlib import Path

import pandas as pd
from math_verify import parse, verify

SEED = 42
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
INSTRUCTION = r"Please reason step by step, and put your final answer within \boxed{}."
MAX_NEW_TOKENS = 1024


def load_problems(count):
    """Return `count` algebra problems from the MATH test split, drawn at random with a fixed seed."""
    from datasets import load_dataset
    test = load_dataset("EleutherAI/hendrycks_math", "algebra", split="test").to_pandas()
    test.insert(0, "problem_id", [f"algebra-{i:04d}" for i in range(len(test))])
    test = test[~test["problem"].str.contains("[asy]", regex=False)]  # these need a drawing
    test["answer"] = test["solution"].map(last_box)
    return test.sample(count, random_state=SEED)[["problem_id", "level", "problem", "answer"]].reset_index(drop=True)


def last_box(text):
    """Return what is inside the last \\boxed{...}, or None if there isn't a complete one."""
    start = text.rfind("\\boxed{")
    if start == -1:
        return None
    start += len("\\boxed{")
    depth = 1
    for i in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            return text[start:i]
    return None


def is_correct(answer, right_answer):
    """Say whether two answers mean the same thing, so that 0.5 matches \\frac{1}{2}."""
    if not answer or not answer.strip():
        return False
    if answer.strip() == right_answer.strip():
        return True
    return verify(parse(f"\\boxed{{{right_answer}}}"), parse(f"\\boxed{{{answer}}}"))


def solve(model, tokenizer, problems, tries, max_new_tokens=MAX_NEW_TOKENS):
    """Let the model try each problem `tries` times. Return one record for each try."""
    prompts = [tokenizer.apply_chat_template(
        [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": problem}],
        tokenize=False, add_generation_prompt=True) for problem in problems["problem"]]
    # Padding goes on the left, so that every solution starts straight after its prompt.
    batch = tokenizer(prompts, return_tensors="pt", padding=True, padding_side="left").to(model.device)
    output = model.generate(
        **batch, num_return_sequences=tries, max_new_tokens=max_new_tokens,
        do_sample=True, temperature=0.7, top_p=1.0, top_k=0,  # temperature 0.7, as in HPFA
        # The model's own default is 1.1. That punishes repeating a number from an earlier
        # step, which would cause mistakes that aren't the model's own.
        repetition_penalty=1.0,
        pad_token_id=tokenizer.pad_token_id)
    written = output[:, batch["input_ids"].shape[1]:].cpu()
    ends = {tokenizer.eos_token_id, tokenizer.pad_token_id}
    records = []
    for i, tokens in enumerate(written.tolist()):
        length = next((j for j, token in enumerate(tokens) if token in ends), len(tokens))
        records.append({
            "problem_id": problems["problem_id"].iloc[i // tries],
            "try": i % tries,
            "finished": length < len(tokens) or len(tokens) < max_new_tokens,  # False if it was cut off
            "tokens": length,
            "solution": tokenizer.decode(tokens[:length], skip_special_tokens=True),
        })
    return records


def save_part(records, path):
    """Write one part of the run. The rename comes last, so a half-written file never counts."""
    path = Path(path)
    unfinished = path.with_suffix(".tmp")
    unfinished.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    unfinished.replace(path)


def load_parts(folder):
    """Return every saved try, as one table."""
    lines = [line for path in sorted(Path(folder).glob("part_*.jsonl"))
             for line in path.read_text(encoding="utf-8").split("\n") if line]
    return pd.DataFrame([json.loads(line) for line in lines])


def mark(tries, problems):
    """Add the model's answer, the right answer, and whether they match."""
    tries = tries.merge(problems[["problem_id", "answer"]].rename(columns={"answer": "right_answer"}),
                        on="problem_id", validate="many_to_one")
    tries["answer"] = [last_box(text) or "" for text in tries["solution"]]  # "" when it gave none
    pairs = tries[["answer", "right_answer"]].drop_duplicates()  # many tries give the same answer
    known = {(a, r): is_correct(a, r) for a, r in pairs.itertuples(index=False)}
    tries["correct"] = [known[a, r] for a, r in zip(tries["answer"], tries["right_answer"])]
    return tries


def mixed_problems(marked, at_least=2):
    """Return the ids of problems with at least 2 right tries and at least 2 finished wrong ones.

    A try that was cut off, or that never gave an answer, isn't counted as wrong,
    because it may not contain a mistake.
    """
    wrong = marked["finished"] & (marked["answer"] != "") & ~marked["correct"]
    counts = pd.DataFrame({"problem_id": marked["problem_id"], "right": marked["correct"], "wrong": wrong})
    counts = counts.groupby("problem_id").sum()
    return counts.index[(counts["right"] >= at_least) & (counts["wrong"] >= at_least)].tolist()
