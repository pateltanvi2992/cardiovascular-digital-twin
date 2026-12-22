"""Train two CHD models and automatically save the validation winner for the twin.

Usage:
    python train_model.py data/framingham.csv
    python train_model.py data/framingham.csv --metric auc
    python train_model.py data/nhanes.csv --metric auc --threshold 0.05

--threshold sets the "high risk" probability cutoff (default 20%). For a rare
outcome such as NHANES heart-disease death, use a lower cutoff and --metric auc.
The cutoff, data name and outcome label are saved in the model for the app.

Default selection: highest mean five-fold development accuracy at the existing
20% probability cutoff. Test outcomes never choose the winner. Both candidates
are refitted on all rows; heart_model.joblib contains the selected one.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, confusion_matrix, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

TARGET = "TenYearCHD"
FEATURES = ["male", "age", "currentSmoker", "cigsPerDay", "BPMeds",
            "prevalentStroke", "prevalentHyp", "diabetes", "totChol",
            "sysBP", "diaBP", "BMI", "heartRate", "glucose"]
INCREASING = {"age", "currentSmoker", "cigsPerDay", "prevalentStroke",
              "prevalentHyp", "diabetes", "totChol", "sysBP", "BMI", "glucose"}
THRESHOLD = 0.20
SEED = 42
ROOT = Path(__file__).resolve().parent
SELECTION_FIELDS = {"accuracy": "cv_accuracy", "balanced_accuracy": "cv_balanced_accuracy",
                    "auc": "cv_auc"}


def load_data(path):
    df = pd.read_csv(path)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Column(s) missing from CSV: {missing}")
    df = df[FEATURES + [TARGET]].apply(pd.to_numeric, errors="raise")
    if df[TARGET].isna().any() or set(df[TARGET].unique()) != {0, 1}:
        raise ValueError("TenYearCHD must contain both 0 and 1, with no missing labels.")
    if np.isinf(df.to_numpy()).any() or df[FEATURES].isna().all().any():
        raise ValueError("Remove infinite values and populate entirely missing features.")
    if df[FEATURES].duplicated().any():
        raise ValueError("Repeated predictor rows found. Resolve repeated patients or use "
                         "patient-grouped validation before comparing these models.")
    # Never fill labels; the pipelines learn predictor medians within each fit.
    return df[FEATURES], df[TARGET].astype(int)


def make_candidates():
    logistic = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(C=0.01, solver="lbfgs", max_iter=3000,
                                           random_state=SEED)),
    ])
    # Original boosting/calibration settings, with imputation now INSIDE each
    # calibration fold, rather than computed from the entire CSV.
    boosting_base = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("classifier", HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=300, random_state=SEED,
            monotonic_cst=[int(f in INCREASING) for f in FEATURES])),
    ])
    boosting = CalibratedClassifierCV(boosting_base, method="isotonic", cv=5,
                                      ensemble=True)
    return {
        "logistic_regression": {"model": logistic, "label": "Logistic Regression",
                                "monotonic": False},
        "hist_gradient_boosting": {"model": boosting,
                                   "label": "Calibrated Histogram Gradient Boosting",
                                   "monotonic": True},
    }


def probability_metrics(y, probability):
    pred = (probability >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "auc": float(roc_auc_score(y, probability)),
        "average_precision": float(average_precision_score(y, probability)),
        "brier": float(brier_score_loss(y, probability)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "true_negative": int(tn), "false_positive": int(fp),
        "false_negative": int(fn), "true_positive": int(tp),
    }


def compare_candidates(candidates, X, y, splits):
    rows, probabilities = [], {}
    for name, candidate in candidates.items():
        oof = np.empty(len(y))
        fold_scores = []
        for train, valid in splits:
            fitted = clone(candidate["model"]).fit(X.iloc[train], y.iloc[train])
            p = fitted.predict_proba(X.iloc[valid])[:, 1]
            oof[valid] = p
            fold_scores.append(probability_metrics(y.iloc[valid], p))
        probabilities[name] = oof
        row = {"model": name, "model_name": candidate["label"],
               "monotonic_constraints_preserved": candidate["monotonic"]}
        for field in ["accuracy", "balanced_accuracy", "auc", "average_precision",
                      "brier", "recall", "precision"]:
            values = [score[field] for score in fold_scores]
            row[f"cv_{field}"] = float(np.mean(values))
            row[f"cv_{field}_sd"] = float(np.std(values, ddof=1))
        row["fold_scores"] = fold_scores
        rows.append(row)
        print(f"{candidate['label']}: CV accuracy@{THRESHOLD:.0%}={row['cv_accuracy']:.4f}; "
              f"AUC={row['cv_auc']:.4f}; recall@{THRESHOLD:.0%}={row['cv_recall']:.4f}", flush=True)
    return rows, probabilities


def choose_winner(rows, metric):
    # Accuracy remains the primary objective when requested; exact ties use AUC,
    # then lower Brier. No holdout/test quantities are available to this function.
    field = SELECTION_FIELDS[metric]
    return max(rows, key=lambda row: (row[field], row["cv_auc"], -row["cv_brier"]))


def save_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
    os.replace(temporary, path)


def save_bundle(path, bundle):
    # Prevent the app from opening a partially written model during retraining.
    temporary = path.with_name(path.name + ".tmp")
    joblib.dump(bundle, temporary)
    os.replace(temporary, path)


DATA_INFO = {"training_data": "the Framingham Heart Study",
             "outcome_label": "10-year CHD risk"}


def describe_data(csv_path):
    name = Path(csv_path).stem.lower()
    if "nhanes" in name:
        return {"training_data": "CDC NHANES with linked mortality",
                "outcome_label": "10-year heart-disease death risk"}
    if "framingham" in name:
        return dict(DATA_INFO)
    return {"training_data": Path(csv_path).name, "outcome_label": "10-year risk"}


def make_bundle(model, candidate, selected_row, X, metric, scope):
    return {
        **DATA_INFO,
        "model": model, "features": FEATURES, "medians": X.median().to_dict(),
        "model_name": candidate["label"], "selected_model": selected_row["model"],
        "selection_metric": metric, "selection_threshold": THRESHOLD,
        "selection_cv_score": selected_row[SELECTION_FIELDS[metric]],
        "monotonic_constraints_preserved": candidate["monotonic"],
        "training_scope": scope,
    }


def train(csv_path, output_dir=None, metric="accuracy"):
    csv_path = Path(csv_path)
    is_nhanes = "nhanes" in csv_path.stem.lower()
    default_folder = "models_nhanes" if is_nhanes else "models_framingham"
    output_dir = Path(output_dir) if output_dir else ROOT / default_folder
    if output_dir.resolve() == ROOT / "models":
        raise ValueError("Choose a separate output directory for training.")
    X, y = load_data(csv_path)
    DATA_INFO.update(describe_data(csv_path))
    if metric == "accuracy" and y.mean() < 0.10:
        print(f"WARNING: only {y.mean():.1%} have the outcome. Accuracy will favour a model "
              "that flags almost nobody; use --metric auc.", flush=True)
    dev_idx, test_idx = train_test_split(np.arange(len(y)), test_size=0.25,
                                        stratify=y, random_state=SEED)
    X_dev, y_dev = X.iloc[dev_idx], y.iloc[dev_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
    if y_dev.value_counts().min() < 7:
        raise ValueError("Not enough cases in each class for nested five-fold calibration.")
    splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X_dev, y_dev))
    candidates = make_candidates()
    print(f"Comparing two models on {len(y_dev)} development rows; "
          f"selection metric={metric}; probability cutoff={THRESHOLD:.0%}", flush=True)
    rows, probabilities = compare_candidates(candidates, X_dev, y_dev, splits)
    selected = choose_winner(rows, metric)
    name = selected["model"]
    print(f"Winner selected BEFORE test evaluation: {selected['model_name']}", flush=True)

    evaluated = clone(candidates[name]["model"]).fit(X_dev, y_dev)
    p = evaluated.predict_proba(X_test)[:, 1]
    test = probability_metrics(y_test, p)
    metrics = {
        "selected_model": name, "selection_metric": metric,
        "selection_cv_score": round(selected[SELECTION_FIELDS[metric]], 4),
        "rows": len(y), "disease_rate": round(float(y.mean()), 3),
        "auc": round(test["auc"], 3),
        "average_precision": round(test["average_precision"], 3),
        "brier": round(test["brier"], 3),
        f"accuracy@{THRESHOLD:.0%}": round(test["accuracy"], 3),
        f"balanced_accuracy@{THRESHOLD:.0%}": round(test["balanced_accuracy"], 3),
        f"recall@{THRESHOLD:.0%}": round(test["recall"], 3),
        f"precision@{THRESHOLD:.0%}": round(test["precision"], 3),
        "always_no_accuracy": round(1 - float(y_test.mean()), 3),
    }
    report = {
        "winner": name, "metric": metric, "threshold": THRESHOLD,
        "tie_breakers": ["higher cv_auc", "lower cv_brier"],
        "candidates": rows, "winner_test_metrics": test,
        "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "split": {"seed": SEED, "development": dev_idx.tolist(), "test": test_idx.tolist()},
        "notes": [
            "Five-fold stratified development CV chooses the winner; test outcomes never choose it.",
            f"Both candidates use the same folds, features, and {THRESHOLD:.0%} classification threshold.",
            "Preprocessing and boosting calibration are fitted inside each training fold.",
            "CV scores are selection scores, not unbiased estimates for the selected strategy.",
            "The 25% test split matches the previously reported split; it is not new external validation.",
            "Only the selected model is tested here. Final app/candidate models refit on all rows.",
            "A higher accuracy can come with lower recall; inspect both in the comparison.",
            "Logistic regression does not enforce the original increasing-feature constraints.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    evaluation_bundle = make_bundle(evaluated, candidates[name], selected, X_dev,
                                     metric, "development_only")
    save_bundle(output_dir / "heart_model_evaluation.joblib", evaluation_bundle)
    pd.DataFrame({"csv_row_index": test_idx, "actual": y_test.to_numpy(),
                  "probability": p}).to_csv(output_dir / "test_predictions.csv", index=False)
    fold_ids = np.empty(len(y_dev), dtype=int)
    for fold_id, (_, valid) in enumerate(splits):
        fold_ids[valid] = fold_id
    pd.DataFrame({"csv_row_index": dev_idx, "actual": y_dev.to_numpy(),
                  "fold": fold_ids, **probabilities}).to_csv(
                      output_dir / "development_predictions.csv", index=False)
    save_json(output_dir / "comparison.json", report)
    save_json(output_dir / "metrics.json", metrics)

    final_bundles = {}
    for row in rows:
        candidate_name = row["model"]
        candidate = candidates[candidate_name]
        final = clone(candidate["model"]).fit(X, y)
        final_bundles[candidate_name] = make_bundle(final, candidate, row, X, metric, "all_rows")
        save_bundle(output_dir / f"candidate_{candidate_name}.joblib", final_bundles[candidate_name])
    # This existing filename is what the twin loads, regardless of which model won.
    save_bundle(output_dir / "heart_model.joblib", final_bundles[name])
    print(f"\nSaved selected app model: {output_dir / 'heart_model.joblib'}", flush=True)
    for key, value in metrics.items():
        print(f"  {key:<28} {value}")
    print(f"\nSelection metric: {metric}. Classification cutoff: {THRESHOLD:.0%}.")
    print("Use --metric auc or --metric balanced_accuracy to choose a different objective.")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=Path("data/framingham.csv"))
    parser.add_argument("--metric", choices=list(SELECTION_FIELDS), default="accuracy")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--threshold", type=float, default=THRESHOLD,
                        help="high-risk probability cutoff (default 0.20)")
    args = parser.parse_args()
    THRESHOLD = args.threshold          # module-level: used by every metric and the bundle
    # A single worker also avoids Windows thread-pool pipe restrictions.
    with threadpool_limits(limits=1):
        train(args.csv, args.output_dir, args.metric)
