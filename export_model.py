"""Write the dashboard's JSON files from a trained joblib model.

Usage (after train_model.py):
    python export_model.py                       # models_framingham/ -> models/
    python export_model.py --from-dir models_framingham --to-dir models

The dashboard reads models/heart_model.json, so it does not need scikit-learn.
Only the logistic regression can be exported this way.
Load only joblib files you made yourself or trust.
"""
import argparse
import json
import shutil
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent


def export(from_dir, to_dir):
    bundle = joblib.load(from_dir / "heart_model.joblib")
    if bundle["selected_model"] != "logistic_regression":
        raise SystemExit(f"Cannot export {bundle['model_name']}: the dashboard scores "
                         "logistic regression only.")
    steps = bundle["model"].named_steps
    features = bundle["features"]
    out = {
        "features": features,
        "medians": dict(zip(features, steps["imputer"].statistics_.tolist())),
        "training_data": bundle["training_data"],
        "outcome_label": bundle["outcome_label"],
        "model_name": bundle["model_name"],
        "selection_metric": bundle["selection_metric"],
        "selection_threshold": bundle["selection_threshold"],
        "monotonic_constraints_preserved": bundle["monotonic_constraints_preserved"],
        "mean": steps["scaler"].mean_.tolist(),
        "scale": steps["scaler"].scale_.tolist(),
        "weights": steps["classifier"].coef_[0].tolist(),
        "intercept": float(steps["classifier"].intercept_[0]),
    }
    to_dir.mkdir(parents=True, exist_ok=True)
    (to_dir / "heart_model.json").write_text(json.dumps(out), encoding="utf-8")
    shutil.copy(from_dir / "metrics.json", to_dir / "metrics.json")
    print(f"Saved {to_dir / 'heart_model.json'} and {to_dir / 'metrics.json'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--from-dir", type=Path, default=ROOT / "models_framingham")
    p.add_argument("--to-dir", type=Path, default=ROOT / "models")
    a = p.parse_args()
    export(a.from_dir, a.to_dir)
