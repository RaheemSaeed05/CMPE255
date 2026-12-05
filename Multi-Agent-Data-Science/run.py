"""Coordinate risk-limited handoffs between the three experiment roles."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent
ROLES = {"split": "split-profile", "select": "select-model", "audit": "audit-holdout"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_once(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def split(dataset, result, cache):
    from data_stage import prepare

    X, final_X, y, final_y, profile = prepare(dataset)
    if set(X.index) & set(final_X.index):
        raise ValueError("Row identifiers overlap.")
    if set(X.attrs["groups"]) & set(final_X.attrs["groups"]):
        raise ValueError("Dependency groups overlap.")
    if list(X.columns) != list(final_X.columns):
        raise ValueError("Feature schemas differ.")
    joblib.dump((X, y), cache / "development.pkl", compress=3)
    joblib.dump((final_X, final_y), cache / "sealed.pkl", compress=3)
    write_once(result / "profile.json", profile)
    return {"development_rows": len(X), "sealed_rows": len(final_X),
            "row_overlap": 0, "group_overlap": 0}


def select(dataset, result, cache):
    from model_stage import select as select_models

    X, y = joblib.load(cache / "development.pkl")
    winner, baseline, selection = select_models(X, y)
    model_file = cache / "models.pkl"
    joblib.dump((winner, baseline), model_file, compress=3)
    selection["fitted_models_sha256"] = digest(model_file)
    write_once(result / "selection.json", selection)
    return {"winner": selection["winner"], "selection_sha256": digest(result / "selection.json")}


def audit(dataset, result, cache):
    from eval_stage import evaluate

    selection = json.loads((result / "selection.json").read_text())
    receipt = json.loads((result / "02-select.json").read_text())
    if digest(result / "selection.json") != receipt["selection_sha256"]:
        raise ValueError("Selection record changed after model lock.")
    model_file = cache / "models.pkl"
    if digest(model_file) != selection["fitted_models_sha256"]:
        raise ValueError("Fitted models differ from locked handoff.")
    winner, baseline = joblib.load(model_file)
    X, y = joblib.load(cache / "sealed.pkl")
    scores = evaluate(winner, baseline, X, y)
    write_once(result / "holdout.json", scores)
    return {"holdout_rows": len(y), "selection_sha256": receipt["selection_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=[*ROLES, "all"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", choices=["titanic", "adult", "both"], default="both")
    args = parser.parse_args()
    datasets = ["titanic", "adult"] if args.dataset == "both" else [args.dataset]
    for index, (role, skill) in enumerate(ROLES.items(), start=1):
        if args.role not in (role, "all"):
            continue
        skill_file = ROOT / "skills" / skill / "SKILL.md"
        for dataset in datasets:
            folder = args.output / dataset
            folder.mkdir(parents=True, exist_ok=True)
            cache = args.output / ".handoffs" / dataset
            cache.mkdir(parents=True, exist_ok=True, mode=0o700)
            if index > 1 and not (folder / f"{index-1:02}-{list(ROLES)[index-2]}.json").exists():
                raise SystemExit(f"{dataset}: prior role has no completion receipt.")
            # Atomic claim also prevents concurrent or accidental repeated final scoring.
            claim = cache / (role + ".claimed")
            with claim.open("x") as stream:
                stream.write(str(os.getpid()))
            info = {"dataset": dataset, "role": role, "skill": skill,
                    "skill_sha256": digest(skill_file)}
            info.update({"split": split, "select": select, "audit": audit}[role](dataset, folder, cache))
            write_once(folder / f"{index:02}-{role}.json", info)
            print(dataset, role, "complete", flush=True)


if __name__ == "__main__":
    main()
