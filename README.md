# Do wrong maths steps cluster by error type?

A small pilot on first-wrong steps, hidden states and hand labels.

**[Spot the mistake](https://thearyamaan.github.io/failure-type-clusters/)**: read ten wrong steps, choose what went wrong in each, and see how a model grouped them.

## Question

When a language model's step-by-step maths solution goes wrong, do the first wrong steps fall into distinct groups inside a model's hidden states, and do those groups match the error types a person would name?

## Setup

- **Data:** [ProcessBench](https://huggingface.co/datasets/Qwen/ProcessBench) (Apache 2.0), where experts marked the earliest wrong step in each solution. I use 600 first-wrong steps: all 207 from the `gsm8k` split and 393 sampled from `math`. As a control, I also keep the correct step just before each error, when there is one.
- **Model:** [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), because it is open, fits a free Colab T4 in half precision, and can do school maths itself.
- **Layers:** 7, 14, 21 and 28 of 28 (early, middle, late, last).

## Method

1. Feed the model the problem and the steps up to the target step, then average the hidden states over that step's tokens. This gives one 1,536-number vector per step and layer.
2. Label 50 randomly drawn error steps by hand **before looking at any clusters**, then label them again twice, minutes later and the next morning, each time in a new order and without seeing my earlier answers. I worked some of the first pass out on paper before entering it, so the times in `labels/label_times.json` show when I entered labels, not how long I spent on them. An LLM labelled the same 50 separately while I was on my first pass. I saw its labels only after my second, then settled each disagreement, still before any clustering. Those settled labels are the ones I score against. The third pass came after the clustering, so I use it only to check how consistent I am.
3. Standardise the vectors, reduce them to 50 dimensions with PCA, and run k-means for k = 3 to 8. The k with the highest silhouette score is used.
4. Compare clusters with the hand labels using the adjusted Rand index (ARI: about 0 for chance, 1 for a perfect match) and normalised mutual information (NMI).
5. Repeat the clustering on the step's text alone (TF-IDF) as a baseline. Hidden states are only interesting if they beat it.
6. Check stability over 10 random seeds, and check that a logistic regression can tell error steps from correct ones.

**Label definitions.** When two fit, I pick the mistake that happened first.

| Label | Definition |
|---|---|
| Calculation error | The method is right, but the arithmetic, algebra or counting is carried out wrongly. |
| Wrong formula or concept | It uses a formula, theorem or definition that is false or does not apply here. |
| Invalid logical step | The conclusion does not follow from what came before, though no formula or sum is wrong. |
| Misread the problem | It contradicts, drops or swaps something the problem states or asks for. |
| Unjustified assumption | It relies on something neither given nor proved, such as a guessed value or a special case. |
| Other | None of the above fits, or the step looks correct to me. |

## Results

<!-- results:start -->
| Clustered on | k | ARI with my labels | Chance level (95%) | NMI | Stability across seeds | Error-vs-correct probe |
|---|---|---|---|---|---|---|
| Layer 7 | 4 | 0.23 | 0.06 | 0.36 | 0.76 | 69.0% |
| Layer 14 | 4 | 0.21 | 0.05 | 0.32 | 0.72 | 72.0% |
| Layer 21 | 4 | 0.25 | 0.05 | 0.38 | 0.82 | 71.8% |
| Layer 28 | 4 | 0.24 | 0.06 | 0.35 | 0.74 | 71.1% |
| Text only (TF-IDF) | 3 | 0.20 | 0.06 | 0.31 | 0.49 | 63.7% |

- **Self-agreement on the hand labels (Cohen's kappa):** 0.84 for the third pass (same label on 88% of the 50 steps, begun 10.4 hours after the first pass ended); 1.00 for the second pass (same label on 100% of the 50 steps, begun 8 minutes after the first pass ended).
- **Probe reference points:** guessing scores 50%; step position and length alone score 63.6%.
- **Check against an LLM:** an LLM labelled the same 50 steps separately (kappa with my first pass 0.89). After comparing, I changed 4 of my 50 labels; the scores above use the final labels.
- The figure shows layer 7, the hidden layer with the highest silhouette score.

<details><summary>Extra checks: topic, and hidden states against text</summary>

- **Match with the source dataset (GSM8K or MATH), ARI:** Layer 7 0.41, Layer 14 0.37, Layer 21 0.38, Layer 28 0.37, Text only (TF-IDF) 0.05.
- **Inside each dataset, ARI (GSM8K / MATH):** Layer 7 0.03 / 0.48, Layer 14 0.06 / 0.39, Layer 21 0.03 / 0.53, Layer 28 0.03 / 0.46, Text only (TF-IDF) 0.07 / 0.43. Chance level when labels are shuffled only within a dataset: at most 0.09.
- **Hidden states minus text, ARI with my final labels (95% interval):** Layer 7 0.03 (-0.10 to 0.18), Layer 14 0.01 (-0.13 to 0.17), Layer 21 0.05 (-0.08 to 0.20), Layer 28 0.04 (-0.08 to 0.19).
- **Hidden states minus text, ARI with my original labels (95% interval):** Layer 7 0.13 (-0.01 to 0.28), Layer 14 0.09 (-0.06 to 0.28), Layer 21 0.14 (0.00 to 0.30), Layer 28 0.14 (-0.01 to 0.29).
- **ARI with my original labels:** Layer 7 0.31, Layer 14 0.28, Layer 21 0.33, Layer 28 0.32, Text only (TF-IDF) 0.19.
- **ARI with my third-pass labels:** Layer 7 0.28, Layer 14 0.31, Layer 21 0.29, Layer 28 0.29, Text only (TF-IDF) 0.20.

</details>
<!-- results:end -->

## Figure

![UMAP of the 600 first-wrong steps, coloured by cluster, with hand labels as marker shapes](figures/umap_clusters.png)

UMAP is used only to draw this picture. The clustering happens in the 50 PCA dimensions.

## What I learned

The clusters match the error types better than chance (ARI 0.21 to 0.25, against a chance level of about 0.06), but clustering the plain text does almost as well (0.20), and 50 labels are too few to tell the two apart. So this pilot does not show that hidden states group mistakes by type.

The clusters look more like kinds of maths than kinds of mistakes. In layer 7, 13 of the 17 calculation errors fall in an algebra-heavy cluster, and 11 of the 12 misreadings fall in a word-problem cluster. Within the GSM8K steps alone, the match almost disappears (ARI 0.03 to 0.06). Within the MATH steps it holds (0.39 to 0.53), but plain text does about as well (0.43).

The control worked better: a simple classifier tells an error step from the correct step before it 69% to 72% of the time, against 64% for text or position alone. The vectors carry some information about *whether* a step is wrong, but not clearly about *how*. The labels matter too: with my original ones, before I changed four, hidden states led text by more (0.28 to 0.33, against 0.19). My third pass gives a similar lead (0.28 to 0.31, against 0.20). On that pass I also chose a different type for 6 of the 50 steps, so for some mistakes the line between types is blurry.

## Limits

- The model mostly reads solutions written by **other** models, so this shows how it represents those steps, not why the original model failed.
- There are only 50 hand labels, all from one annotator, so the ARI is noisy. The chance column in the results shows how noisy.
- My second labelling pass came minutes after the first, so its perfect self-agreement mostly shows memory. The third, the next morning, is the fairer test, but one night is still a short gap, and by then I had seen the LLM's labels for the four steps I changed.
- It covers one domain (maths), one small model, and one way of summarising a step (the average over its tokens).

## Round two (in progress)

The pilot left three doubts: the model was reading other models' mistakes, the topic got in the way, and 50 labels were too few. So in round two the model makes its own mistakes, on algebra only, and there will be about 300 labels. My guess is in [GUESS.md](GUESS.md), written before any of these steps was labelled or grouped.

**Done so far: finding the first wrong step.** Qwen2.5-1.5B-Instruct tried 1,000 algebra problems 16 times each. For a failed solution, `wrong_step.py` does two things:

1. **Compare.** The first step with a result that no correct solution to the same problem has is the suspect.
2. **Restart.** The model starts again 16 times from just before the suspect, and 16 times from just after it. If it usually recovers from before (at least 8 of 16) and almost never from after (at most 1), that step is where it went wrong. If not, the search moves earlier or later.

I've tested 648 solutions: one from each of 498 problems, and a second one from 150 of them. They gave a clear answer for 412. For the rest it says so instead of guessing. 308 of the 412 have a step before the mistake. I use the first 300 of those, plus 26 from the second person's 100 that have none.

**Is the marking right?** I read 20 solutions, 10 marked right and 10 marked wrong, and decided on each one before seeing its mark. The marking agreed with me on all **20 of 20**.

**Does it find the right step?** I chose the first wrong step in 50 solutions myself, before seeing any of its answers. The bar was 40 matches. It matched **45 of 50** (95% range 79% to 96%). A step picked at random would match about 14. In three of the five misses, I had picked an earlier slip that the model could still recover from, and in one I couldn't tell. `python check_finder.py` repeats the comparison.

**Fixed before any step was labelled:**

- **The steps.** The second person's 100 come first. Then I add other settled solutions, in the random order they were tested, until 300 of the steps have a step before them. If one failed solution from each problem isn't enough, second ones follow at the end. A mistake in the very first step has no change to look at, so it can't be grouped.
- **Four ways to group.** A: the hidden state at the wrong step. B: the change from the step before. C: that change, minus the ordinary change. D: the text of the step.
- **The ordinary change** is the average change at the same place in up to 8 correct solutions to the same problem. It has to be separate for each problem: taking one average away from every step moves them all by the same amount, and the groups don't change.
- **Six groups** each time, because there are six kinds of mistake, and **layer 21**, because it scored highest in round one. Other layers and numbers of groups are only a check.
- **The 95% range** comes from drawing whole problems again and again, because two mistakes on one problem aren't independent. Each grouping is also scored against the step's place in the solution, in case it only sorts early steps from late ones.

`groups.py` refuses to run until the list is complete and every step has a label.

**Next:**

- **Label the steps by hand,** with a second person labelling 100 of them separately.
- **Score the four groupings** against the labels.
- **Repeat with a larger model** reading the same steps.
- **Name the groups with an LLM agent,** and check whether its names describe the mistake or only the topic.

## How to run

**Colab:** open [01_extract.ipynb](https://colab.research.google.com/github/thearyamaan/failure-type-clusters/blob/main/01_extract.ipynb) or [02_cluster.ipynb](https://colab.research.google.com/github/thearyamaan/failure-type-clusters/blob/main/02_cluster.ipynb), choose a T4 GPU runtime, and run all. The vectors are not in git because of their size, so `02_cluster.ipynb` runs the extraction first when they are missing. The numbers above come from a run on an Apple GPU; another GPU can shift them slightly.

**Locally** (Python 3.11 or newer):

```bash
pip install -r requirements.txt jupyter
```

Run `01_extract.ipynb`, then label with `python label.py 1` (then `python label.py 2` and `3` for the repeat passes, ideally days later), then run `02_cluster.ipynb`, which fills in the results above.

| File | What it is |
|---|---|
| `01_extract.ipynb` | Data, model, one vector per step and layer |
| `label.py` | Small browser page for hand-labelling |
| `02_cluster.ipynb` | Clustering, comparisons, figure; writes the results table |
| `labels/hand_labels.csv` | The 50 hand-labelled steps, three passes |
| `labels/reviewed_labels.csv` | The LLM's labels and my final labels |
| `docs/index.html`, `make_page.py` | The Spot the mistake page, and the script that fills it in |
| `labels/reasons.csv`, `labels/round1_groups.csv` | My reasons for the ten steps on the page, and the group the model put each one in |
| `03_generate.ipynb`, `solutions.py` | Round two: the model solves the problems, and its answers are marked |
| `04_first_wrong_step.ipynb`, `wrong_step.py` | Round two: finds the first wrong step |
| `pick_step.py`, `labels/first_wrong_steps.csv` | The page I chose 50 first wrong steps on, and my choices |
| `check_finder.py`, `data/finder_answers.csv` | The finder's answers, compared with mine |
| `label_100.py`, `data/second_labeller.jsonl` | The page and the 100 steps for the second person |
| `choose_steps.py`, `label_300.py` | Collects the steps to label, and the page I label them on |
| `states.py` | Saves the hidden states at each mistake and the step before |
| `check_labels.py` | How often the second person and I agree (kappa) |
| `groups.py` | Groups the mistakes four ways and scores each way |
| `name_groups.py` | A language model names each group, and a judge tests the names against random groups |

The hand labels are my own; I changed four of them after comparing with an LLM's labels (`labels/reviewed_labels.csv`).
