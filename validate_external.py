"""External validation of the SAVED twin model on another dataset (no retraining).

Usage:
    python validate_external.py data/nhanes.csv
    python validate_external.py data/nhanes.csv --model models_framingham/heart_model.joblib

The CSV needs the Framingham columns (as written by nhanes_to_framingham.py).
Missing predictor values are filled by the model's own training medians.

Reports
  * discrimination: AUC (with bootstrap 95% CI), average precision
  * calibration:    mean predicted vs observed risk, calibration slope and
                    intercept, Brier score, observed vs predicted by risk decile
  * at the model's own cutoff (20% by default): recall, precision, accuracy, and the "always no" accuracy
  * recalibrated:   the same model with only its intercept adjusted to the new
                    population (common practice when the event rate differs)
Saves results/external_<name>.json and results/external_<name>_calibration.png
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             precision_score, recall_score, roc_auc_score)

HERE = Path(__file__).resolve().parent
TARGET = "TenYearCHD"
THRESHOLD = 0.20


def at_cutoff(y, p, cut=None):
    pred = (p >= (THRESHOLD if cut is None else cut)).astype(int)
    return {"accuracy": accuracy_score(y, pred),
            "recall": recall_score(y, pred, zero_division=0),
            "precision": precision_score(y, pred, zero_division=0),
            "flagged_share": float(pred.mean())}


def calibration(y, p):
    lp = logit(np.clip(p, 1e-6, 1 - 1e-6))
    slope_fit = LogisticRegression(C=1e6, max_iter=1000).fit(lp.reshape(-1, 1), y)
    # intercept-only update with the model's log-odds as a fixed offset
    shift = brentq(lambda a: np.sum(y - expit(a + lp)), -20, 20)
    return {"slope": float(slope_fit.coef_[0, 0]),
            "intercept": float(slope_fit.intercept_[0]),
            "intercept_shift": float(shift)}, lp


def bootstrap_auc(y, p, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    vals, idx = [], np.arange(len(y))
    for _ in range(n):
        s = rng.choice(idx, len(idx))
        if y[s].min() != y[s].max():
            vals.append(roc_auc_score(y[s], p[s]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def deciles(y, p):
    q = pd.qcut(p, 10, labels=False, duplicates="drop")
    t = pd.DataFrame({"bin": q, "y": y, "p": p}).groupby("bin").agg(
        n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"))
    return t.reset_index(drop=True)


def plot(table_raw, table_recal, path, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, ax = plt.subplots(figsize=(4.8, 4.6), dpi=150)
    hi = max(table_raw["predicted"].max(), table_raw["observed"].max(),
             table_recal["predicted"].max()) * 1.08
    ax.plot([0, hi], [0, hi], color="0.6", lw=1, ls="--", label="perfect")
    ax.plot(table_raw["predicted"], table_raw["observed"], "o-", color="#1f5fa8",
            ms=4, label="saved model")
    ax.plot(table_recal["predicted"], table_recal["observed"], "s-", color="#d9822b",
            ms=4, label="intercept recalibrated")
    ax.set_xlim(0, hi), ax.set_ylim(0, hi)
    ax.set_xlabel("Predicted 10-year risk (decile mean)")
    ax.set_ylabel("Observed event rate")
    ax.set_title(title, fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--model", type=Path, default=HERE / "models_framingham" / "heart_model.joblib")
    ap.add_argument("--out-dir", type=Path, default=HERE / "results")
    a = ap.parse_args()

    bundle = joblib.load(a.model)
    model, features = bundle["model"], bundle["features"]
    df = pd.read_csv(a.csv)
    missing = [c for c in features + [TARGET] if c not in df.columns]
    if missing:
        raise SystemExit(f"Column(s) missing from {a.csv}: {missing}")
    df = df[df[TARGET].notna()]
    X = df[features].apply(pd.to_numeric, errors="coerce")
    missing_share = {k: round(float(v), 4) for k, v in X.isna().mean().items()}
    X = X.fillna(pd.Series(bundle["medians"]))          # same rule as the app
    y = df[TARGET].astype(int).to_numpy()
    p = model.predict_proba(X)[:, 1]
    global THRESHOLD
    THRESHOLD = bundle.get("selection_threshold", THRESHOLD)   # the model's own cutoff

    cal, lp = calibration(y, p)
    p_recal = expit(lp + cal["intercept_shift"])
    name = a.csv.stem
    res = {
        "dataset": str(a.csv), "model": str(a.model),
        "model_name": bundle.get("model_name"),
        "rows": int(len(y)), "events": int(y.sum()), "event_rate": float(y.mean()),
        "auc": float(roc_auc_score(y, p)), "auc_95ci": bootstrap_auc(y, p),
        "average_precision": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "mean_predicted_risk": float(p.mean()),
        "calibration": cal,
        "at_cutoff": at_cutoff(y, p),
        "cutoff": THRESHOLD,
        "always_no_accuracy": float(1 - y.mean()),
        "recalibrated": {"brier": float(brier_score_loss(y, p_recal)),
                         "mean_predicted_risk": float(p_recal.mean()),
                         "at_cutoff": at_cutoff(y, p_recal)},
        "missing_share_filled_with_training_median": missing_share,
        "notes": ["AUC is unchanged by intercept recalibration (ranking is the same).",
                  "Accuracy is reported only for comparison with 'always no'."],
    }
    t_raw, t_recal = deciles(y, p), deciles(y, p_recal)
    res["deciles"] = t_raw.round(4).to_dict(orient="list")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / f"external_{name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    png = plot(t_raw, t_recal, a.out_dir / f"external_{name}_calibration.png",
               f"Calibration on {name} (n={len(y):,}, events={int(y.sum()):,})")

    c = res["at_cutoff"]
    print(f"External validation of {res['model_name']} on {a.csv}")
    print(f"  rows {res['rows']:,}   events {res['events']:,}   event rate {res['event_rate']:.3f}")
    print(f"  AUC                 {res['auc']:.3f}  (95% CI {res['auc_95ci'][0]:.3f}-"
          f"{res['auc_95ci'][1]:.3f})")
    print(f"  average precision   {res['average_precision']:.3f}")
    print(f"  Brier               {res['brier']:.3f}")
    print(f"  mean predicted risk {res['mean_predicted_risk']:.3f}  vs observed "
          f"{res['event_rate']:.3f}")
    print(f"  calibration slope   {cal['slope']:.2f}   (1.00 = ideal)")
    print(f"  at {THRESHOLD:.0%} cutoff: recall {c['recall']:.3f}  precision {c['precision']:.3f}  "
          f"accuracy {c['accuracy']:.3f}  (always-no accuracy {res['always_no_accuracy']:.3f})")
    r = res["recalibrated"]
    print(f"  after intercept recalibration: mean risk {r['mean_predicted_risk']:.3f}, "
          f"Brier {r['brier']:.3f}, recall@{THRESHOLD:.0%} {r['at_cutoff']['recall']:.3f}")
    print(f"\nSaved {a.out_dir / f'external_{name}.json'}" + (f" and {png}" if png else ""))


if __name__ == "__main__":
    main()
