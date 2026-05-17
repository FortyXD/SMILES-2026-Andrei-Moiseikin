# SMILES-2026 Hallucination Detection Solution

## Reproducibility

```bash
pip install -r requirements.txt
python solution.py
```

## Final Approach

I modified the three files:

- `aggregation.py`: replaces final-token-only pooling with a richer feature
  vector built from selected middle and late layers. For each sample it
  concatenates final-token states, last-8-token means, last-32-token means,
  late-layer full-sequence means, late final-vs-tail differences, and compact
  scalar norm/cosine drift features.
- `probe.py`: replaces the starter MLP with a regularized logistic probe over
  the 128 most label-informative standardized features. A default threshold is
  selected from out-of-fold predictions, while validation folds can override it
  through `fit_hyperparameters`.
- `splitting.py`: replaces a single holdout with five stratified folds, each
  with an internal validation split. This gives more stable reported metrics.


## Experiments and Discarded Ideas

- The first version was simple and fast, but it used too little information from the model’s response.
- A larger neural probe was risky because there were only 689 labeled examples and many hidden dimensions. A logistic probe using selected features was more stable.
- A more complex ensemble over raw, selected, and PCA features overfit the training folds and achieved only about 72.28% fold test accuracy, so it was replaced with the simpler selected-feature probe.
- A balanced logistic probe using 256 selected features reached about 74.60% fold test accuracy. Removing class weighting, lowering regularization strength to `C=0.01`, and selecting 128 features improved accuracy to about 76.34%.
- A single train/validation/test split depends heavily on the random seed and leaves the labeled holdout rows out of the final submission model. The fold-based split avoids this issue without changing `solution.py`.
