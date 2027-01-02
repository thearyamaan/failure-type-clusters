# Round one: a pilot with 50 labels

This is the first version of the project, kept in full. [Round two](README.md) is the main result. The labels use [the six kinds](README.md#the-six-kinds).

Round one used 600 first wrong steps from [ProcessBench](https://huggingface.co/datasets/Qwen/ProcessBench), mostly written by other models. The clusters matched my labels better than chance (0.21 to 0.25, against about 0.06), but sorting the plain text did almost as well (0.20), and 50 labels were too few to tell the two apart. They looked more like kinds of maths than kinds of mistakes. In layer 7, 13 of the 17 calculation errors fell in an algebra-heavy cluster, and 11 of the 12 misreadings in a word-problem cluster.

The control worked better: a simple classifier told an error step from the correct step before it 69% to 72% of the time, against 64% for text or position alone.

## Method

- **Data:** [ProcessBench](https://huggingface.co/datasets/Qwen/ProcessBench) (Apache 2.0), where experts marked the earliest wrong step in each solution. I use 600 first-wrong steps: all 207 from the `gsm8k` split and 393 sampled from `math`. As a control, I also keep the correct step just before each error, when there is one.
- **Model:** [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), because it is open, fits a free Colab T4 in half precision, and can do school maths itself.
- **Layers:** 7, 14, 21 and 28 of 28 (early, middle, late, last).

1. Feed the model the problem and the steps up to the target step, then average the hidden states over that step's tokens. This gives one 1,536-number vector per step and layer.
2. Label 50 randomly drawn error steps by hand **before looking at any clusters**, then label them again twice, minutes later and the next morning, each time in a new order and without seeing my earlier answers. I worked some of the first pass out on paper before entering it, so the times in `labels/label_times.json` show when I entered labels, not how long I spent on them. An LLM labelled the same 50 separately while I was on my first pass. I saw its labels only after my second, then settled each disagreement, still before any clustering. Those settled labels are the ones I score against. The third pass came after the clustering, so I use it only to check how consistent I am.
3. Standardise the vectors, reduce them to 50 dimensions with PCA, and run k-means for k = 3 to 8. The k with the highest silhouette score is used.
4. Compare clusters with the hand labels using the adjusted Rand index (ARI: about 0 for chance, 1 for a perfect match) and normalised mutual information (NMI).
5. Repeat the clustering on the step's text alone (TF-IDF) as a baseline. Hidden states are only interesting if they beat it.
6. Check stability over 10 random seeds, and check that a logistic regression can tell error steps from correct ones.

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

![UMAP of the 600 first-wrong steps, coloured by cluster, with hand labels as marker shapes](figures/umap_clusters.png)

UMAP is used only to draw this picture. The clustering happens in the 50 PCA dimensions.

The labels matter: with my original ones, before I changed four, hidden states led text by more (0.28 to 0.33, against 0.19). My third pass gives a similar lead (0.28 to 0.31, against 0.20). On that pass I also chose a different type for 6 of the 50 steps.

## Limits

- The model mostly reads solutions written by **other** models, so this shows how it represents those steps, not why the original model failed.
- There are only 50 hand labels, all from one annotator, so the scores are noisy. The chance column shows how noisy.
- My second labelling pass came minutes after the first, so its perfect self-agreement mostly shows memory. The third, the next morning, is the fairer test, but one night is still a short gap, and by then I had seen the LLM's labels for the four steps I changed.

## How to run

Open [01_extract.ipynb](https://colab.research.google.com/github/thearyamaan/failure-type-clusters/blob/main/01_extract.ipynb) or [02_cluster.ipynb](https://colab.research.google.com/github/thearyamaan/failure-type-clusters/blob/main/02_cluster.ipynb), choose a T4 GPU runtime, and run all. The vectors are not in git because of their size, so `02_cluster.ipynb` runs the extraction first when they are missing. The numbers on this page come from a run on an Apple GPU; another GPU can shift them slightly.
