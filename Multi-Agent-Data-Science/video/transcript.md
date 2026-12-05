# CMPE 255 narrated walkthrough

The video includes synthetic narration and synchronized open captions.

## 0:00  Two prediction tasks

Can a model beat the predictions we could make from the class proportions alone? We asked that question twice. On Titanic, the target is passenger survival. On Adult, the target is annual income above fifty thousand dollars. Each run uses the same three skill contracts. We can follow the handoffs from raw records to the final score.

## 0:20  Agent handoffs

In the skills folder, each role has a SKILL.md file with its inputs, decisions, and required evidence. The data agent controls the split. The selection agent receives only development features and labels. The audit agent evaluates the two frozen predictors. That division matters because seeing test scores while making modeling decisions would reward tuning to the test.

## 0:43  What the development profiles reveal

In the Titanic development set, some ages are missing. A median from the training fold gives the pipeline a value to use. Passengers on a shared ticket may be related. The split keeps them together, along with records that have identical predictor values. For Adult, the data agent uses the source training file, removes exact duplicate records, and groups identical input profiles. The development profile counts missing occupations. A fitted categorical imputer handles these gaps later, separately in each fold.

## 1:15  Selection inside the pipeline

The selector creates five stratified, group-aware folds. A validation group cannot also appear in the training portion of its fold. In each training fold, the pipeline learns numeric medians, scaling parameters, and the categorical encoding. An unseen category is ignored during transformation. None of those preprocessing choices requires the validation or test labels. We compare three fixed candidates. The winner has the highest mean validation average precision, with a preset order for ties. Average precision measures how well the model ranks positive cases. We also report precision and recall at the unchanged decision rule.

## 1:55  Titanic survival

On Titanic survival, random forest won on development data. Its mean cross-validation average precision was 0.798. On the 178 held-out records, average precision was 0.901. The class-prior baseline scored 0.382. The model identified 55 of the 68 survivors at the fixed decision rule. It missed 13.

## 2:20  Adult income

On Adult income, random forest won on development data. Its mean cross-validation average precision was 0.797. On the 6,507 held-out records, average precision was 0.819. The class-prior baseline scored 0.241. The model identified 948 of the 1,568 higher-income records at the fixed decision rule. It missed 620.

## 2:47  Interpretation and reproduction

The prior baseline gives everyone the same score. Its average precision is the positive class prevalence, even when its default labels never predict a positive. A model can rank examples well and still miss many positive cases at its default threshold. That is why the audit keeps the confusion matrix. Titanic represents a single voyage. Adult is a historical sample. These measurements alone cannot establish future performance or fairness across groups. To reproduce the comparison, use the command in the README. For each dataset, inspect the split profile, the cross-validation results, and the final holdout report in that order.
