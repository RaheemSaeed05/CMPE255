"""Development-only model selection for binary classification benchmarks."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SEED = 255
N_FOLDS = 5
PRIMARY = "average_precision"
BASELINE = "prior"
# Ordered from simplest to most complex. This order resolves exact score ties.
CANDIDATES = {
    BASELINE: DummyClassifier(strategy="prior"),
    "logistic_regression": LogisticRegression(C=1.0, max_iter=1500, random_state=SEED),
    "random_forest": RandomForestClassifier(
        n_estimators=80, min_samples_leaf=3, random_state=SEED, n_jobs=2
    ),
}
SCORING = {
    "average_precision": "average_precision",
    "roc_auc": "roc_auc",
    "balanced_accuracy": "balanced_accuracy",
    "accuracy": "accuracy",
    "f1": "f1",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
}


def _pipeline(classifier):
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    features = ColumnTransformer([
        ("numeric", numeric, make_column_selector(dtype_include=np.number)),
        ("categorical", categorical, make_column_selector(dtype_exclude=np.number)),
    ])
    return Pipeline([("features", features), ("classifier", clone(classifier))])


def select(X_dev, y_dev):
    """Return fitted winner, fitted prior baseline, and JSON-ready development evidence."""
    if not isinstance(X_dev, pd.DataFrame):
        raise TypeError("Pass a pandas DataFrame with stable feature names.")
    if isinstance(y_dev, pd.Series) and not y_dev.index.equals(X_dev.index):
        raise ValueError("Development feature and target indexes must align.")
    counts = pd.Series(y_dev).value_counts(dropna=False)
    if set(counts.index) != {0, 1} or counts.min() < N_FOLDS:
        raise ValueError("Expected binary 0/1 labels with at least five examples per class.")

    groups = np.asarray(X_dev.attrs.get("groups"))
    if groups.shape != (len(X_dev),) or pd.isna(groups).any():
        raise ValueError("Pass one nonmissing dependency group per development row.")
    folds = list(StratifiedGroupKFold(
        n_splits=N_FOLDS, shuffle=True, random_state=SEED
    ).split(X_dev, y_dev, groups))
    target = np.asarray(y_dev)
    fold_sizes = []
    for train, valid in folds:
        if set(groups[train]).intersection(groups[valid]):
            raise ValueError("A dependency group appears on both sides of a CV fold.")
        if len(np.unique(target[train])) != 2 or len(np.unique(target[valid])) != 2:
            raise ValueError("A development fold lacks one class.")
        fold_sizes.append({
            "training_rows": len(train), "validation_rows": len(valid),
            "validation_positives": int(target[valid].sum()), "overlapping_groups": 0,
        })
    results = {}
    for name, estimator in CANDIDATES.items():
        scores = cross_validate(
            _pipeline(estimator), X_dev, y_dev, cv=folds,
            scoring=SCORING, error_score="raise",
        )
        results[name] = {}
        for metric in SCORING:
            values = scores[f"test_{metric}"]
            if not np.all(np.isfinite(values)):
                raise ValueError(f"Non-finite {metric} score for {name}.")
            results[name][metric] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
                "folds": values.tolist(),
            }

    winner = max(CANDIDATES, key=lambda name: results[name][PRIMARY]["mean"])
    prior = _pipeline(CANDIDATES[BASELINE]).fit(X_dev, y_dev)
    fitted = prior if winner == BASELINE else _pipeline(CANDIDATES[winner]).fit(X_dev, y_dev)
    selection = {
        "winner": winner,
        "baseline": BASELINE,
        "primary_metric": PRIMARY,
        "tie_break_order": list(CANDIDATES),
        "cv": {"kind": "StratifiedGroupKFold", "folds": N_FOLDS, "shuffle": True, "seed": SEED, "fold_audit": fold_sizes},
        "cv_results": results,
        "decision_rule": "Highest unrounded mean fold average precision; first in tie-break order wins.",
        "decision_threshold": "Estimator default predict rule, unchanged across folds and holdout.",
    }
    return fitted, prior, selection
