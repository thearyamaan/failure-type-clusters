"""Round two, step 5: read each solution up to its first wrong step, and save what is inside the model there.

    python states.py                               the model that wrote the solutions
    python states.py Qwen/Qwen2.5-3B-Instruct      a larger model reading the same steps

For each mistake it saves three vectors in each of four layers:
    before    the step just before the first wrong step
    wrong     the first wrong step
    usual     the ordinary change at that place: the average change from one step to the next, at the
              same place in up to 8 correct solutions to the same problem

One ordinary change for all the mistakes together would be useless. Taking the same thing away from every
mistake moves them all by the same amount, and the groups stay exactly as they were.

The vectors go to data/states/, which is too big for GitHub. What the groups are made from is small, and goes
to data/spaces_MODEL.npz: each vector cut down to its 50 main directions, for A (the wrong step), B (the
change) and C (the change minus the ordinary change). This takes a GPU, or a laptop with 16 GB of memory.
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from solutions import INSTRUCTION, MODEL_NAME, SEED
from wrong_step import split_steps

ROOT = Path(__file__).parent
STEPS = ROOT / "data" / "first_wrong_steps.jsonl"
DEPTHS = (0.25, 0.5, 0.75, 1.0)  # layers 7, 14, 21 and 28 of 28, the same as in round one
CORRECT_ONES = 8


def layers_of(model):
    return [round(depth * model.config.num_hidden_layers) for depth in DEPTHS]


def step_ranges(prompt, steps):
    """Return the text the model reads, and where each step starts and ends in it, without the blank lines."""
    text, ranges = prompt, []
    for step in steps:
        start = len(text) + len(step) - len(step.lstrip())
        text += step
        ranges.append((start, max(start + 1, len(text.rstrip()))))
    return text, ranges


def step_vectors(model, tokenizer, problem, steps, wanted):
    """Return the average hidden state over each wanted step (counted from 1), as an array (steps, layers, size)."""
    import torch
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": problem}],
        tokenize=False, add_generation_prompt=True)  # exactly what the model saw when it wrote the solution
    text, ranges = step_ranges(prompt, steps[:max(wanted)])
    read = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    with torch.no_grad():
        output = model(torch.tensor([read["input_ids"]], device=model.device), output_hidden_states=True,
                       use_cache=False, logits_to_keep=1)
    vectors = []
    for number in wanted:
        start, end = ranges[number - 1]
        tokens = [i for i, (a, b) in enumerate(read["offset_mapping"]) if a < end and b > start]
        # float32 before averaging: adding up many half-precision numbers loses accuracy
        vectors.append(np.stack([output.hidden_states[layer][0, tokens].float().mean(dim=0).cpu().numpy()
                                 for layer in layers_of(model)]))
    return np.stack(vectors)


def same_place(correct, wrong):
    """Return (steps, place) for up to 8 correct solutions with at least two steps.

    The place is the number of the wrong step, or the last step of a solution that ends before it.
    """
    solutions = [steps for steps in map(split_steps, correct) if len(steps) > 1]
    return [(steps, min(wrong, len(steps))) for steps in solutions[:CORRECT_ONES]]


def read_all(model, tokenizer, rows, correct, folder):
    """Save before, wrong and usual for each row. Each row gets its own file, so a stopped run carries on."""
    folder.mkdir(parents=True, exist_ok=True)
    for row in rows:
        path = folder / f"{row['key'].replace('/', '_')}.npz"
        if path.exists():
            continue
        before, wrong = step_vectors(model, tokenizer, row["problem"], row["steps"], [row["wrong"] - 1, row["wrong"]])
        changes = []
        for steps, place in same_place(correct[row["problem"]], row["wrong"]):
            first, second = step_vectors(model, tokenizer, row["problem"], steps, [place - 1, place])
            changes.append(second - first)
        assert changes, f"no correct solution with two steps for {row['key']}"
        unfinished = path.with_suffix(".tmp.npz")
        np.savez(unfinished, before=before, wrong=wrong, usual=np.mean(changes, axis=0), solutions=len(changes))
        unfinished.replace(path)


def load_states(rows, folder):
    """Return {"before", "wrong", "usual"}, each an array (rows, layers, size)."""
    files = [np.load(folder / f"{row['key'].replace('/', '_')}.npz") for row in rows]
    states = {name: np.stack([file[name] for file in files]) for name in ("before", "wrong", "usual")}
    assert all(np.isfinite(array).all() for array in states.values()), "NaN or infinity in the vectors"
    return states


def shrink(vectors):
    """Give every number the same weight, then keep the 50 main directions, as in round one."""
    return PCA(min(50, *vectors.shape), random_state=SEED).fit_transform(StandardScaler().fit_transform(vectors))


def make_spaces(states):
    """Return {"A", "B", "C"}, each an array (rows, layers, 50)."""
    before, wrong, usual = states["before"], states["wrong"], states["usual"]
    ways = {"A": wrong, "B": wrong - before, "C": wrong - before - usual}
    return {way: np.stack([shrink(x[:, layer]) for layer in range(x.shape[1])], axis=1).astype("float32") for way, x in ways.items()}


def folder_for(name):
    return ROOT / "data" / "states" / name.split("/")[1]


def spaces_file(name):
    return ROOT / "data" / f"spaces_{name.split('/')[1]}.npz"


def main(name=MODEL_NAME):
    import pandas as pd
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from solutions import load_problems
    rows = [json.loads(line) for line in STEPS.read_text(encoding="utf-8").split("\n") if line]
    rows = [row for row in rows if row["wrong"] > 1]
    marked = pd.read_csv(ROOT / "data" / "solutions" / "marked.csv", dtype={"answer": str, "right_answer": str}, keep_default_na=False)
    texts = load_problems(1000).set_index("problem_id")["problem"]
    right = marked[marked["correct"]].sample(frac=1, random_state=SEED).groupby("problem_id")["solution"].apply(list)
    correct = {texts[problem]: solutions for problem, solutions in right.items()}
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).to(device).eval()
    for start in range(0, len(rows), 10):
        read_all(model, tokenizer, rows[start:start + 10], correct, folder_for(name))
        print(f"{min(start + 10, len(rows))} of {len(rows)}", flush=True)
    np.savez_compressed(spaces_file(name), keys=[row["key"] for row in rows], **make_spaces(load_states(rows, folder_for(name))))


if __name__ == "__main__":
    main(*sys.argv[1:])
