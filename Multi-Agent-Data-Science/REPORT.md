# Predicting Titanic survival and Adult Income

Two historical binary classification tasks test whether the same development protocol can rank positive cases above a class-prior benchmark. Titanic labels passenger survival. Adult labels whether a record's annual income exceeded $50,000.

Titanic selected random forest and reached AP of **0.901** on held-out records, against **0.382** for the prior baseline. Adult Income selected random forest and reached AP of **0.819** on held-out records, against **0.241** for the prior baseline.

## How to read the comparisons

The selection agent chose the highest mean average precision (AP) across five stratified, group-disjoint development folds. AP summarizes precision as recall increases. A constant score yields AP equal to the prevalence of the positive class, which makes the prior baseline informative for both tasks. The audit agent then scored the frozen winner and baseline on the same held-out records. Precision, recall and F1 use the estimators' prespecified class rule.

![Five fold scores and their mean per candidate for Titanic and Adult Income](figures/development-average-precision.png)

Each blue dot represents one development fold. The dark diamond marks the mean used for selection.

## Titanic

The development set contains 713 rows from 452 groups, with 38.4% positive. The final split contains 178 rows from 118 separate groups. Among passengers with a recorded age, the median was 28 years (middle half 20–38). Age was missing for 135 passengers (18.9%). Each fold therefore estimated its own imputation median. Shared tickets and matching feature profiles linked passengers into groups. Predictors were restricted to information available at embarkation.

### Development comparison

| Candidate | AP (mean ± SD) | ROC AUC | Accuracy | Bal. accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Prior baseline | 0.384 ± 0.002 | 0.500 | 0.616 | 0.500 | 0.000 | 0.000 | 0.000 |
| Logistic regression | 0.797 ± 0.058 | 0.831 | 0.783 | 0.762 | 0.742 | 0.675 | 0.702 |
| Random forest | 0.798 ± 0.056 | 0.833 | 0.795 | 0.768 | 0.780 | 0.650 | 0.704 |

Mean fold AP selected **random forest**, ahead of logistic regression by 0.0009. The two leading models were close compared with the fold-to-fold spread. The AP spread is the sample standard deviation across the five validation folds.

### Final performance

| Frozen estimator | AP | ROC AUC | Accuracy | Bal. accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Random forest | 0.901 | 0.915 | 0.860 | 0.850 | 0.821 | 0.809 | 0.815 |
| Prior baseline | 0.382 | 0.500 | 0.618 | 0.500 | 0.000 | 0.000 | 0.000 |

Of 178 held-out passengers, 68 were positive for survival (38.2%). The model identified 55 of those survivors and missed 13. It also assigned the positive label to 12 of 110 actual negatives. At the frozen decision rule, 82.1% of positive calls were correct. The constant-score baseline achieved AP of 0.382, equal to the positive share of the holdout.

[Development profile](results/titanic/profile.json) · [All folds and selection rule](results/titanic/selection.json) · [Final scores](results/titanic/holdout.json)

## Adult Income

The cohort uses the UCI adult.data file. Removing 24 exact duplicate rows left 32,537 records. The development set contains 26,030 rows from 21,739 groups, with 24.1% positive. The final split contains 6,507 rows from 5,443 separate groups. Weekly hours had a median of 40 (middle half 40–45). Occupation was missing for 1,463 records (5.6%). Matching predictor profiles were grouped together. The analysis is unweighted and assumes contemporaneous capital gain and loss are available at scoring time.

### Development comparison

| Candidate | AP (mean ± SD) | ROC AUC | Accuracy | Bal. accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Prior baseline | 0.241 ± 0.000 | 0.500 | 0.759 | 0.500 | 0.000 | 0.000 | 0.000 |
| Logistic regression | 0.757 ± 0.009 | 0.902 | 0.849 | 0.762 | 0.728 | 0.594 | 0.654 |
| Random forest | 0.797 ± 0.008 | 0.915 | 0.861 | 0.771 | 0.776 | 0.597 | 0.675 |

Mean fold AP selected **random forest**, ahead of logistic regression by 0.0400. The AP spread is the sample standard deviation across the five validation folds.

### Final performance

| Frozen estimator | AP | ROC AUC | Accuracy | Bal. accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Random forest | 0.819 | 0.922 | 0.870 | 0.780 | 0.810 | 0.605 | 0.692 |
| Prior baseline | 0.241 | 0.500 | 0.759 | 0.500 | 0.000 | 0.000 | 0.000 |

Of 6,507 held-out observations, 1,568 were positive for annual income over $50,000 (24.1%). The model identified 948 of those higher-income observations and missed 620. It also assigned the positive label to 223 of 4,939 actual negatives. At the frozen decision rule, 81.0% of positive calls were correct. The constant-score baseline achieved AP of 0.241, equal to the positive share of the holdout.

[Development profile](results/adult/profile.json) · [All folds and selection rule](results/adult/selection.json) · [Final scores](results/adult/holdout.json)

## Interpretation and limits

The final scores describe one held-out partition of each historical source. Grouping controls dependence captured by the chosen keys. Unobserved relationships may still cross partitions. Titanic covers a single disaster, so these scores cannot establish performance on another voyage. Adult reports associations within a historical census sample. Changes in income thresholds, prices and populations limit its present-day use. No subgroup fairness evaluation or causal analysis was performed.

Both evaluations retained their original decision rule. Any later changes motivated by the error counts would need a fresh independent test set for a new performance claim.
