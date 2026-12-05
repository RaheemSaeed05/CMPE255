---
name: audit-holdout
description: Evaluate a locked binary classifier and its prior baseline on the same previously sealed holdout after development-only model selection.
---

# Audit a held-out classification run

1. Require a persisted development selection record with the primary metric, candidates, decision rule and winning estimator. Confirm the input feature list excludes the target, its derivatives and post-outcome observations. Stop on overlap between development and final row identifiers or a failed split check.
2. Accept the two fitted pipelines from selection. Use the positive class encoded as 1. Confirm both classes occur in the holdout and each target lines up with its feature row. Preserve the original missingness, feature values and row order.
3. Call the project's `eval_stage.evaluate` once after selection. Fetch probabilities from each frozen pipeline once. Use its class order to locate the positive score for average precision and ROC AUC. For these estimators the predeclared class decision is maximum probability, with ties going to the first class in the estimator's class order.
4. Write all eight outputs for **both** models, including zeros and weak results. The matrix is in true-row, predicted-column order for classes 0 then 1. Undefined precision, recall or F1 is reported as zero. Explain class imbalance using baseline behavior and compare important false positives and false negatives.
5. A disappointing final result closes the run. Record caveats and uncertainty. Any subsequent learning from these final outcomes requires fresh, independently held-out data for a new performance claim.
