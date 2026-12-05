"""Source verification, group-aware partitioning and development-only profiling."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

DATASETS = ("titanic", "adult")
SEED = 255
SOURCES = {
    "titanic": ("https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv",
                "4a437fde05fe5264e1701a7387ac6fb75393772ba38bb2c9c566405af5af4bd7"),
    "adult": ("https://archive.ics.uci.edu/static/public/2/adult.zip",
              "7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb"),
}
TITANIC_FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
ADULT_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
    "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
    "hours-per-week", "native-country", "income",
]
ADULT_FEATURES = [
    "age", "workclass", "education-num", "marital-status", "occupation", "relationship",
    "capital-gain", "capital-loss", "hours-per-week", "native-country",
]


def source_bytes(name):
    url, expected = SOURCES[name]
    filename = "adult.zip" if name == "adult" else "titanic.csv"
    path = Path(__file__).resolve().parent / "data" / filename
    if path.is_file():
        blob = path.read_bytes()
    else:
        with urlopen(url, timeout=60) as response:
            blob = response.read()
    if sha256(blob).hexdigest() != expected:
        raise ValueError(f"Unrecognized {name} source bytes. Review source version before continuing.")
    return blob


def records(name):
    blob = source_bytes(name)
    if name == "titanic":
        raw = pd.read_csv(BytesIO(blob))
        if len(raw) != 891 or not raw.PassengerId.is_unique or set(raw.Survived) != {0, 1}:
            raise ValueError("Unexpected passenger manifest.")
        frame = raw.set_index("PassengerId")
        X = frame[TITANIC_FEATURES].copy()
        X["Pclass"] = X.Pclass.astype(str)
        return X, frame.Survived, frame.Ticket, 0

    with ZipFile(BytesIO(blob)) as archive:
        with archive.open("adult.data") as source:
            raw = pd.read_csv(source, names=ADULT_COLUMNS, na_values="?", skipinitialspace=True)
    if len(raw) != 32561 or set(raw.income) != {"<=50K", ">50K"}:
        raise ValueError("Unexpected Adult source or target encoding.")
    # Remove literal repeats first. Distinct records sharing the model inputs
    # remain in the cohort but must travel together through every split.
    frame = raw.drop_duplicates()
    y = frame.income.eq(">50K").astype(int).rename("income_above_50k")
    return frame[ADULT_FEATURES].copy(), y, None, len(raw) - len(frame)


def independent_groups(X, tickets):
    """Union equal predictor profiles and (when provided) shared ticket parties."""
    profile_ids = X.groupby(list(X.columns), sort=False, dropna=False).ngroup().to_numpy()
    if tickets is None:
        return profile_ids
    parent = list(range(len(X)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for identifiers in [profile_ids, tickets.to_numpy()]:
        first = {}
        for i, value in enumerate(identifiers):
            if pd.notna(value):
                parent[root(i)] = root(first.setdefault(value, i))
    return pd.Series([root(i) for i in range(len(X))]).to_numpy()


def dev_summary(X, y):
    columns = {}
    for key, values in X.items():
        summary = {"missing": int(values.isna().sum()), "distinct": int(values.nunique())}
        if pd.api.types.is_numeric_dtype(values):
            summary["quartiles"] = [float(v) for v in values.quantile([0.25, 0.5, 0.75])]
        else:
            summary["top_counts"] = {str(k): int(v) for k, v in values.value_counts().head(5).items()}
        columns[key] = summary
    return {"class_counts": {str(k): int(v) for k, v in y.value_counts().items()},
            "positive_rate": float(y.mean()), "features": columns}


def prepare(name):
    X, y, tickets, exact_removed = records(name)
    groups = independent_groups(X, tickets)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    dev, test = next(splitter.split(X, y, groups))
    X_dev, X_test = X.iloc[dev].copy(), X.iloc[test].copy()
    y_dev, y_test = y.iloc[dev].copy(), y.iloc[test].copy()
    if set(groups[dev]).intersection(groups[test]) or not X_dev.index.intersection(X_test.index).empty:
        raise RuntimeError("Shared group or row in outer split.")
    X_dev.attrs["groups"] = groups[dev].tolist()
    X_test.attrs["groups"] = groups[test].tolist()
    profile = {
        "dataset": name, "source": SOURCES[name][0], "sha256": SOURCES[name][1],
        "development_rows": len(dev), "holdout_rows": len(test), "raw_rows": len(X) + exact_removed,
        "exact_source_duplicates_removed": exact_removed, "features": list(X),
        "group_rule": "same predictors or shared ticket" if tickets is not None else "same predictors",
        "development_groups": len(set(groups[dev])), "holdout_groups": len(set(groups[test])),
        "shared_groups": 0, "outer_split": "first fold of 5-way shuffled StratifiedGroupKFold, seed 255",
        "development_profile": dev_summary(X_dev, y_dev),
    }
    return X_dev, X_test, y_dev, y_test, profile
