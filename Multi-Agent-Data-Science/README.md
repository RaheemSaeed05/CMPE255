# CMPE 255 • Multi-agent data science

Can the same three data-science skills produce a credible estimate of performance on two different classification tasks? Three separate Codex agents executed the split, model selection and final audit on Titanic survival and Adult Income. Each agent followed a repository-local SKILL.md and passed its result to the next role. The saved decisions and metrics let a reviewer trace both experiments without calling a language model.

**[Watch or download the narrated walkthrough (3:26)](https://raw.githubusercontent.com/RaheemSaeed05/CMPE255/main/Multi-Agent-Data-Science/video/walkthrough.mp4)** · [Timestamped transcript](video/transcript.md) · [Full study with EDA, fold scores and error analysis](REPORT.md)

| Task | Development / final rows | Selected classifier | Mean development AP | Final AP | Prior baseline AP | Final recall |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Titanic survival | 713 / 178 | Random forest | 0.798 | 0.901 | 0.382 | 0.809 |
| Adult income above $50K | 26,030 / 6,507 | Random forest | 0.797 | 0.819 | 0.241 | 0.605 |

Average precision (AP) measures how well the model ranks positive cases. Titanic's two trained candidates finished within 0.001 mean development AP. Adult Income shows why the audit retains multiple metrics. The selected forest achieved 87.0% accuracy while missing 620 of 1,568 higher-income cases.

## Agent handoffs

| Role and skill | Decision | Evidence passed on |
| --- | --- | --- |
| [Split and profile](skills/split-profile/SKILL.md) | Verify the source, define allowed features and seal the first seeded stratified group fold. Group shared tickets and identical predictor profiles. | Development features, labels and group IDs to selection. Source digest, split counts and training-only profile to the reviewer. |
| [Select a model](skills/select-model/SKILL.md) | Compare the prior baseline, logistic regression and random forest on the same five development folds. Fit all learned preprocessing within each Pipeline. | All seven metrics for every fold, the winner, frozen pipelines and hashes. |
| [Audit the holdout](skills/audit-holdout/SKILL.md) | Check the locked selection and model hashes before opening final data. Score at the prespecified decision rule. | Final metrics and both confusion matrices. Post-evaluation reporting uses aggregates. |

The study used distinct agent sessions for the three roles. The Python coordinator supplies deterministic tools for those agents. Its exchange directories and write-once claims guard against accidental mixing and repeated evaluation within a run. They are workflow controls in a shared workspace. A fresh directory reproduces the same benchmark partition and cannot provide independent evidence after tuning.

## Reproduce

From the repository root, use Python 3.12 and run:

```bash
cd Multi-Agent-Data-Science
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py all --output reproduction
python reporting.py --results reproduction --output reproduction/REPORT.md
python -m unittest discover -s tests -v
```

For a **multi-agent replay**, give each row below to a separate coding-agent session in this directory. Start each session after the preceding role has written receipts for both datasets. Use a fresh output directory for the replay.

| Session | Instruction |
| --- | --- |
| Data agent | Read `skills/split-profile/SKILL.md` and `data/README.md`. Follow the contract and run `python run.py split --output replay`. Check the two split receipts. |
| Modeling agent | Read `skills/select-model/SKILL.md` and the split receipts. Work exclusively from development handoffs. Run `python run.py select --output replay`. Report the winners and verify the selection receipts. |
| Audit agent | Read `skills/audit-holdout/SKILL.md`. Verify disjoint split receipts and frozen selections for both datasets. Run `python run.py audit --output replay` once, then interpret the baseline and winner using the final metrics. |

## Artifacts

- [Dataset snapshots, prediction-time feature lists and provenance](data/README.md)
- [Titanic run](results/titanic) and [Adult Income run](results/adult), including skill fingerprints, split checks, fold metrics and final scores
- [Frozen fitted pipelines](models), stored as `(winner, baseline)` tuples with joblib. Compare the file SHA-256 with the corresponding selection record before using a trusted copy.
- [Split implementation](data_stage.py), [model selection](model_stage.py), [holdout audit](eval_stage.py), [coordinator](run.py), and [report generator](reporting.py)
- [Guardrail tests](tests) and [pinned dependencies](requirements.txt)

The skills are original to this assignment. Adult uses a stratified, group-disjoint holdout drawn from the UCI training file. The official Adult test file was outside the study. Both experiments concern historical cohorts. The report discusses unobserved related records, subgroup fairness and limits on generalization.
