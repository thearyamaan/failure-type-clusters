"""Round two, steps 8 and 9: a language model names each group, and a test shows whether the names mean anything.

    GEMINI_API_KEY=... python name_groups.py

1. Name. The namer reads 10 steps from a group and writes a short name and one sentence. It never sees my
   labels, or the six kinds of mistake I used.
2. Test. A judge gets the name, the sentence and 10 other steps, 5 from that group and 5 from the rest, and
   says which belong. Guessing gets 5 of 10 right.
3. Rival. The same is done with groups of the same sizes made at random. A good name has to beat those.

Every answer is saved in data/names.json, so a stopped run carries on.
"""

import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
SAVED = ROOT / "data" / "names.json"
MODEL_NAME = "gemini-3.5-flash-lite"
ADDRESS = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"
READ, IN, OUT = 10, 5, 5
TESTS = 4        # tests of each name, each with other steps where the group is large enough
LONGEST = 1500   # characters of a step that are shown

NAME = """Below are {count} steps from solutions to algebra problems. Each one contains a mistake. A program put these steps in
the same group. What do they have in common that steps in other groups probably don't?

Write a short name for the group (at most 6 words) and one sentence that would let someone else decide whether a new step
belongs to it.

{steps}"""

JUDGE = """A program sorted wrong steps from algebra solutions into groups. One group is described like this:

Name: {name}
Description: {description}

Here are {count} other steps. Exactly {inside} of them are from this group. Which ones? Give their numbers, most certain first.

{steps}"""


def ask(prompt, shape):
    """Send one question to the language model and return its answer, which has to fit `shape`."""
    import requests
    for wait in (5, 15, 30, 60, 60, None):
        reply = requests.post(ADDRESS.format(MODEL_NAME), headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, timeout=120, json={
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json", "responseJsonSchema": shape}})
        if reply.status_code == 200:
            return json.loads(reply.json()["candidates"][0]["content"]["parts"][-1]["text"])
        if reply.status_code not in (429, 500, 503) or wait is None:
            sys.exit(f"the language model answered {reply.status_code}: {reply.text[:300]}")
        time.sleep(wait)


def show(texts):
    return "\n\n".join(f"Step {i}:\n{text.strip()[:LONGEST]}" for i, text in enumerate(texts, 1))


def name_group(texts, ask=ask):
    shape = {"type": "object", "properties": {"name": {"type": "string"}, "description": {"type": "string"}}, "required": ["name", "description"]}
    return ask(NAME.format(count=len(texts), steps=show(texts)), shape)


def judge(name, texts, inside, ask=ask):
    """Return the numbers (from 0) of the steps the judge puts in the group."""
    shape = {"type": "object", "properties": {"steps": {"type": "array", "items": {"type": "integer"}}}, "required": ["steps"]}
    answer = ask(JUDGE.format(name=name["name"], description=name["description"], count=len(texts), inside=inside, steps=show(texts)), shape)
    chosen = list(dict.fromkeys(number - 1 for number in answer["steps"] if 1 <= number <= len(texts)))
    return chosen[:inside]


def draw(groups, which, rng):
    """Return the 10 steps to name a group from, and its tests as (steps, which of them are from the group)."""
    inside = rng.sample([i for i, g in enumerate(groups) if g == which], sum(g == which for g in groups))
    outside = [i for i, g in enumerate(groups) if g != which]
    if len(inside) < READ + IN:
        return None  # too small to name and test with different steps
    read, new = inside[:READ], inside[READ:]
    tests = []
    for _ in range(TESTS):
        mixed = rng.sample(new, IN) + rng.sample(outside, OUT)
        rng.shuffle(mixed)
        tests.append((mixed, [groups[i] == which for i in mixed]))
    return read, tests


def try_names(texts, groups, seed, ask=ask, saved=None, save=lambda: None, title=""):
    """Name and test every group. Returns one record for each group, with the share of steps the judge got right."""
    saved = {} if saved is None else saved
    for which in sorted(set(groups)):
        place = f"{title}/{which}"
        if place in saved:
            continue
        drawn = draw(list(groups), which, random.Random(f"{seed} {place}"))
        if drawn is None:
            saved[place] = {"size": sum(g == which for g in groups), "name": None}
        else:
            read, tests = drawn
            name = name_group([texts[i] for i in read], ask)
            right = []
            for steps, belongs in tests:
                chosen = judge(name, [texts[i] for i in steps], IN, ask)
                right.append(sum((i in chosen) == inside for i, inside in enumerate(belongs)) / len(steps))
            saved[place] = {"size": sum(g == which for g in groups), **name, "right": right}
        save()
    return {place: record for place, record in saved.items() if place.startswith(f"{title}/")}


def average(records):
    """Return the average share right and its 95% range, from drawing whole groups again and again."""
    scores = np.array([np.mean(record["right"]) for record in records.values() if record["name"]])
    drawn = np.random.default_rng(42).choice(scores, (2000, len(scores))).mean(axis=1)
    return scores.mean(), np.quantile(drawn, [0.025, 0.975])


def main():
    from groups import SEED, four_ways, group
    from label_300 import load_labels
    from solutions import MODEL_NAME as STUDIED
    from states import STEPS, spaces_file
    everything = [json.loads(line) for line in STEPS.read_text(encoding="utf-8").split("\n") if line]
    if any(row["key"] not in load_labels() for row in everything):
        sys.exit("Label every step first. No groups are made before that.")
    texts = [row["steps"][row["wrong"] - 1] for row in everything if row["wrong"] > 1]
    saved = json.loads(SAVED.read_text(encoding="utf-8")) if SAVED.exists() else {}

    def save():
        SAVED.write_text(json.dumps(saved, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("way            the judge got right (guessing: 50%)")
    for way, vectors in four_ways(np.load(spaces_file(STUDIED)), texts).items():
        groups = group(vectors).tolist()
        mixed = random.Random(f"{SEED} {way}").sample(groups, len(groups))  # the same sizes, but the steps are dealt out at random
        for title, sorted_into in ((way, groups), (f"{way}, at random", mixed)):
            share, (low, high) = average(try_names(texts, sorted_into, SEED, saved=saved, save=save, title=title))
            print(f"{title:14} {share:.0%} ({low:.0%} to {high:.0%})", flush=True)
        for place, record in saved.items():
            if place.startswith(f"{way}/") and record["name"]:
                print(f"    {record['size']:3} steps, {np.mean(record['right']):.0%}: {record['name']}. {record['description']}")


if __name__ == "__main__":
    main()
