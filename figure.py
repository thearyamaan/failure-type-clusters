"""Draw round two's main result, figures/four_ways.png and .pdf, from the files groups.py saves.

    python figure.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
WAYS = {"A": "The wrong step", "B": "The change from\nthe step before", "C": "That change, minus\nthe ordinary change", "D": "The text alone"}
MODELS = {"1.5B": ("Qwen2.5-1.5B, which made them", "#257de0", "o", -0.14), "3B": ("Qwen2.5-3B, reading them", "#f47230", "s", 0.14)}


def main():
    plt.rcParams.update({"font.size": 11, "font.family": "sans-serif", "pdf.fonttype": 42})
    picture, axes = plt.subplots(figsize=(7.2, 3.5))
    axes.axvline(0, color="#666666", linewidth=1)
    for size, (name, colour, marker, move) in MODELS.items():
        ways = json.loads((ROOT / "data" / f"scores_Qwen2.5-{size}-Instruct.json").read_text(encoding="utf-8"))["ways"]
        for row, way in enumerate(WAYS):
            if way == "D":  # the text needs no model, so it is the same for both
                if size == "3B":
                    continue
                name, colour, marker, move = "No model", "#666666", "D", 0
            score, (low, high) = ways[way]["score"], ways[way]["range"]
            axes.plot([low, high], [row + move] * 2, color=colour, linewidth=2, solid_capstyle="round")
            axes.plot(score, row + move, marker, color=colour, markersize=8, markeredgecolor="white", label=name if row in (0, 3) else None)
            axes.text(high + 0.004, row + move, f"{score:.2f}", va="center", fontsize=10, color="#191919")
    axes.set_yticks(range(len(WAYS)), list(WAYS.values()))
    axes.set_ylim(len(WAYS) - 0.5, -0.5)
    axes.set_xlim(-0.03, 0.16)
    axes.set_xticks([0, 0.05, 0.1, 0.15])
    axes.set_xlabel("Match with my labels (0 is chance, 1 is perfect)", color="#666666")
    axes.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(length=0)
    for side in ("top", "right", "left", "bottom"):
        axes.spines[side].set_visible(False)
    shown, names = axes.get_legend_handles_labels()
    order = sorted(range(len(names)), key=lambda i: names[i] == "No model")
    picture.legend([shown[i] for i in order], [names[i] for i in order], loc="upper left", ncols=3, frameon=False, fontsize=10, handletextpad=0.3, columnspacing=1.5)
    picture.tight_layout(rect=(0, 0, 1, 0.92))
    for kind in ("png", "pdf"):
        picture.savefig(ROOT / "figures" / f"four_ways.{kind}", dpi=200, metadata={"CreationDate": None} if kind == "pdf" else None)


if __name__ == "__main__":
    main()
