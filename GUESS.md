# Guess for round two, written before the test

31 December 2026. None of round two's steps have been labelled or grouped yet.

300 first wrong steps will be labelled by hand, then sorted into groups in four ways:

- **A:** the hidden state at the wrong step
- **B:** the change in hidden state from the step before
- **C:** that change, minus the usual change between two correct steps
- **D:** the text of the step alone

Each way is scored against the labels with the adjusted Rand index: about 0 for chance, 1 for a perfect match. One way counts as better only if the 95% range of the difference between two scores leaves out 0.

## The guess

- The change (B) against the wrong step (A): No clear difference
- Inside the model against the text (D): No clear difference
- Score for A: 0.12
- Score for B: 0.14
- Score for C: 0.14
- Score for D: 0.10
- Why: A snapshot mostly holds the topic and wording. With only algebra, that helps less, so scores drop from round one. Subtracting the step before removes the topic but leaves a small, noisy signal.
