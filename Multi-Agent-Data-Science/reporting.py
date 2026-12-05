"""Rebuild the study report using only saved aggregate evidence."""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter

DATASETS = {
    "titanic": ("Titanic", "survival", "survivors", "passengers"),
    "adult": ("Adult Income", "annual income over $50,000", "higher-income observations", "observations"),
}
NAMES = {"prior": "Prior baseline", "logistic_regression": "Logistic regression", "random_forest": "Random forest"}
METRICS = {
    "average_precision": "AP", "roc_auc": "ROC AUC", "accuracy": "Accuracy",
    "balanced_accuracy": "Bal. accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1",
}


def table(header, rows):
    return "\n".join(
        "| " + " | ".join(map(str, row)) + " |"
        for row in [header, ["---"] * len(header), *rows]
    )


def plot_folds(results, destination):
    fig, axes = plt.subplots(1, len(results), figsize=(10, 3.1), sharey=True, layout="constrained")
    for ax, (key, (_, selection, _)) in zip(axes, results.items()):
        candidates = selection["tie_break_order"]
        for y, candidate in enumerate(candidates):
            values = selection["cv_results"][candidate]["average_precision"]
            offsets = [-.10, -.05, 0, .05, .10]
            ax.scatter(values["folds"], [y + d for d in offsets], s=35, c="#5b8ca2", alpha=.8)
            ax.scatter(values["mean"], y, s=82, facecolor="#102f42", edgecolor="white", marker="D", zorder=4)
        ax.set_yticks(range(len(candidates)), labels=[NAMES[c] for c in candidates])
        ax.set_title(DATASETS[key][0], loc="left", fontweight="bold")
        ax.set_xlim(0, 1)
        ax.set_ylim(2.5, -.5)
        ax.xaxis.set_major_locator(MultipleLocator(.25))
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.set_xlabel("Average precision")
        ax.grid(axis="x", color="#dce4e7", linewidth=.7)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.savefig(destination, dpi=155, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def profile_summary(key, profile):
    n = profile["development_rows"]
    dev = profile["development_profile"]
    features = dev["features"]
    groups = profile["development_groups"]
    split = (
        f'The development set contains {n:,} rows from {groups:,} groups, with '
        f'{dev["positive_rate"]:.1%} positive. The final split contains '
        f'{profile["holdout_rows"]:,} rows from {profile["holdout_groups"]:,} separate groups.'
    )
    if key == "titanic":
        missing = features["Age"]["missing"]
        q1, median, q3 = features["Age"]["quartiles"]
        return (f'{split} Among passengers with a recorded age, the median was {median:g} years '
                f'(middle half {q1:g}–{q3:g}). Age was missing for {missing:,} passengers '
                f'({missing/n:.1%}). Each fold therefore estimated its own imputation median. '
                'Shared tickets and matching feature profiles linked passengers into groups. '
                'Predictors were restricted to information available at embarkation.')
    missing = features["occupation"]["missing"]
    hours = features["hours-per-week"]["quartiles"]
    return (f'The cohort uses the UCI adult.data file. Removing '
            f'{profile["exact_source_duplicates_removed"]:,} exact duplicate rows left '
            f'{n+profile["holdout_rows"]:,} records. {split} '
            f'Weekly hours had a median of {hours[1]:g} (middle half {hours[0]:g}–{hours[2]:g}). '
            f'Occupation was missing for {missing:,} records ({missing/n:.1%}). '
            'Matching predictor profiles were grouped together. The analysis is unweighted '
            'and assumes contemporaneous capital gain and loss are available at scoring time.')


def dataset_section(key, records, source_dir, report_dir):
    profile, selection, holdout = records
    name, outcome, positives, unit = DATASETS[key]
    winner = selection["winner"]
    scores = holdout["winner"]
    baseline = holdout["baseline"]
    (tn, fp), (fn, tp) = scores["confusion_matrix"]
    count = tn + fp + fn + tp
    cv = selection["cv_results"]
    cv_rows = []
    for candidate in selection["tie_break_order"]:
        metrics = cv[candidate]
        ap = metrics["average_precision"]
        cv_rows.append([
            NAMES[candidate], f'{ap["mean"]:.3f} ± {ap["std"]:.3f}',
            *[f'{metrics[m]["mean"]:.3f}' for m in list(METRICS)[1:]],
        ])
    development = table(["Candidate", "AP (mean ± SD)", *list(METRICS.values())[1:]], cv_rows)
    final = table(["Frozen estimator", *METRICS.values()], [
        [NAMES[model], *[f"{values[m]:.3f}" for m in METRICS]]
        for model, values in [(winner, scores), (selection["baseline"], baseline)]
    ])
    links = " · ".join(
        f"[{label}]({os.path.relpath(source_dir / (file + '.json'), report_dir)})"
        for file, label in [("profile", "Development profile"), ("selection", "All folds and selection rule"), ("holdout", "Final scores")]
    )
    ordered = sorted(cv, key=lambda name: cv[name]["average_precision"]["mean"], reverse=True)
    runner = ordered[1]
    gap = cv[winner]["average_precision"]["mean"] - cv[runner]["average_precision"]["mean"]
    close_call = (" The two leading models were close compared with the fold-to-fold spread." 
                  if gap < .005 else "")
    return f"""## {name}

{profile_summary(key, profile)}

### Development comparison

{development}

Mean fold AP selected **{NAMES[winner].lower()}**, ahead of {NAMES[runner].lower()} by {gap:.4f}.{close_call} The AP spread is the sample standard deviation across the five validation folds.

### Final performance

{final}

Of {count:,} held-out {unit}, {tp + fn:,} were positive for {outcome} ({(tp + fn) / count:.1%}). The model identified {tp:,} of those {positives} and missed {fn:,}. It also assigned the positive label to {fp:,} of {tn + fp:,} actual negatives. At the frozen decision rule, {scores["precision"]:.1%} of positive calls were correct. The constant-score baseline achieved AP of {baseline["average_precision"]:.3f}, equal to the positive share of the holdout.

{links}
"""


def build(results_dir, output):
    records = {
        key: tuple(json.loads((results_dir / key / f"{stage}.json").read_text())
                   for stage in ("profile", "selection", "holdout"))
        for key in DATASETS
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    figures = output.parent / "figures"
    figures.mkdir(exist_ok=True)
    plot_folds(records, figures / "development-average-precision.png")
    intro = """# Predicting Titanic survival and Adult Income

Two historical binary classification tasks test whether the same development protocol can rank positive cases above a class-prior benchmark. Titanic labels passenger survival. Adult labels whether a record's annual income exceeded $50,000.

## How to read the comparisons

The selection agent chose the highest mean average precision (AP) across five stratified, group-disjoint development folds. AP summarizes precision as recall increases. A constant score yields AP equal to the prevalence of the positive class, which makes the prior baseline informative for both tasks. The audit agent then scored the frozen winner and baseline on the same held-out records. Precision, recall and F1 use the estimators' prespecified class rule.

![Five fold scores and their mean per candidate for Titanic and Adult Income](figures/development-average-precision.png)

Each blue dot represents one development fold. The dark diamond marks the mean used for selection.
"""
    findings = []
    for key, (_, selection, holdout) in records.items():
        winner = NAMES[selection["winner"]].lower()
        score, prior = (holdout[k]["average_precision"] for k in ("winner", "baseline"))
        findings.append(f'{DATASETS[key][0]} selected {winner} and reached AP of **{score:.3f}** '
                        f'on held-out records, against **{prior:.3f}** for the prior baseline.')
    intro = intro.replace("## How to read", " ".join(findings) + "\n\n## How to read")
    sections = [dataset_section(k, v, results_dir / k, output.parent) for k, v in records.items()]
    limitations = """## Interpretation and limits

The final scores describe one held-out partition of each historical source. Grouping controls dependence captured by the chosen keys. Unobserved relationships may still cross partitions. Titanic covers a single disaster, so these scores cannot establish performance on another voyage. Adult reports associations within a historical census sample. Changes in income thresholds, prices and populations limit its present-day use. No subgroup fairness evaluation or causal analysis was performed.

Both evaluations retained their original decision rule. Any later changes motivated by the error counts would need a fresh independent test set for a new performance claim.
"""
    output.write_text("\n".join([intro, *sections, limitations]), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"), help="Directory containing stage JSON by dataset")
    parser.add_argument("--output", type=Path, default=Path("REPORT.md"), help="Destination Markdown file")
    args = parser.parse_args()
    build(args.results, args.output)
