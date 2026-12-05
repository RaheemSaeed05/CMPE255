---
name: select-model
description: Compare prespecified binary classifiers on development data using stratified folds, fold-fitted preprocessing, a prior baseline and multiple metrics. Freeze the selection before final evaluation.
---

# Select a binary classifier

**Inputs.** Accept only the development feature frame and aligned binary target, with one documented dependency group per row in the frame metadata. Require both classes, at least five examples per class, a documented positive label, and an upstream feature allowlist. Reject prediction-time identifiers, outcomes and outcome-derived columns. Return the task to the splitting agent when the unit of independence is unclear.

1. Before training, fix the candidate order, five-fold stratified group split with shuffling (seed 255), positive class (1), primary metric (average precision), and default classification rule. Include a prior-probability baseline, logistic regression and a random forest. Use the repository's fixed configurations in `model_stage.py`.
2. Call `select(X_dev, y_dev)`. For each candidate, fit a new scikit-learn Pipeline on each fold's training subset. Learn imputation, numeric scaling and the one-hot vocabulary there. Unknown categories must remain scoreable. Check disjoint group membership and presence of both classes on each side of every fold.
3. Record each fold's average precision, ROC AUC, balanced accuracy, accuracy, precision, recall and F1. Keep the mean and sample standard deviation. Stop on a failed fit or a nonfinite score. Never omit a weak fold.
4. Select the highest unrounded mean average precision. Break exact ties using the original order, including the baseline as an eligible winner. Refit the chosen pipeline and baseline on the full development partition.
5. Hand the two fitted pipelines and the selection record to the evaluation agent. Freeze candidate identities, score rule and preprocessing before any final labels or scores are released. Never request a split change or retune based on final results.
