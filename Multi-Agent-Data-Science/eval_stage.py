"""Score two already fitted binary classifiers against a sealed holdout."""
import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)


def _score(model, features, truth):
    classes = np.asarray(model.classes_)
    if classes.shape != (2,) or set(classes.tolist()) != {0, 1}:
        raise ValueError("Both fitted estimators must expose binary classes 0 and 1.")
    probabilities = np.asarray(model.predict_proba(features))
    if probabilities.shape != (len(truth), 2) or not np.isfinite(probabilities).all():
        raise ValueError("Expected one finite probability per row and class.")
    if ((probabilities < 0) | (probabilities > 1)).any() or not np.allclose(
        probabilities.sum(axis=1), 1
    ):
        raise ValueError("Class probabilities must lie in [0, 1] and sum to 1.")
    positive_score = probabilities[:, np.flatnonzero(classes == 1)[0]]
    # The registered estimators predict the most probable class; ties favor the
    # first class in classes_. This reuses the single probability prediction.
    predicted = classes[probabilities.argmax(axis=1)]
    return {
        "average_precision": float(average_precision_score(truth, positive_score)),
        "roc_auc": float(roc_auc_score(truth, positive_score)),
        "accuracy": float(accuracy_score(truth, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "precision": float(precision_score(truth, predicted, zero_division=0)),
        "recall": float(recall_score(truth, predicted, zero_division=0)),
        "f1": float(f1_score(truth, predicted, zero_division=0)),
        "confusion_matrix": confusion_matrix(truth, predicted, labels=[0, 1]).tolist(),
    }


def evaluate(winner, baseline, X_test, y_test):
    """Read final labels only after selection. Positive class is integer 1."""
    truth = np.asarray(y_test)
    if truth.ndim != 1 or len(X_test) != len(truth) or set(truth.tolist()) != {0, 1}:
        raise ValueError("Holdout must contain aligned feature rows and both classes 0/1.")
    if hasattr(X_test, "index") and hasattr(y_test, "index"):
        if not X_test.index.equals(y_test.index):
            raise ValueError("Feature and label row indices differ.")
    return {
        "winner": _score(winner, X_test, truth),
        "baseline": _score(baseline, X_test, truth),
    }
