"""Run beside train_model.py with the original NHANES CSV and saved folds."""
from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import PredefinedSplit, cross_val_predict
from sklearn.metrics import average_precision_score, precision_score, recall_score, accuracy_score
from threadpoolctl import threadpool_limits
from train_model import load_data, SEED

root = Path(__file__).resolve().parent
features, labels = load_data(root / "data/nhanes.csv")
dev = pd.read_csv(root / "models_nhanes/development_predictions.csv")
test = pd.read_csv(root / "models_nhanes/test_predictions.csv")
indices = pd.concat([dev.csv_row_index, test.csv_row_index])
if sorted(indices.tolist()) != list(range(len(labels))):
    raise ValueError("Prediction indices must partition the original CSV exactly.")
for frame in (dev, test):
    if not (labels.iloc[frame.csv_row_index].to_numpy() == frame.actual.to_numpy()).all():
        raise ValueError("Use the original CSV in its original row order.")
if set(dev.fold) != set(range(5)):
    raise ValueError("Expected development fold numbers 0 through 4.")
X = features.iloc[dev.csv_row_index]
y = dev.actual.to_numpy()
scores = dev[['logistic_regression', 'hist_gradient_boosting']].copy()
scores['equal_blend'] = scores.mean(axis=1)
with threadpool_limits(limits=1):
    for classifier in (RandomForestClassifier, ExtraTreesClassifier):
        model = make_pipeline(SimpleImputer(strategy='median'),
            classifier(n_estimators=400, min_samples_leaf=20, random_state=SEED, n_jobs=2))
        scores[classifier.__name__] = cross_val_predict(
            model, X, y, cv=PredefinedSplit(dev.fold), method='predict_proba')[:, 1]
rows = []
for name, prob in scores.items():
    ap = average_precision_score(y, prob)
    for threshold in (.01, .02, .03, .05, .10, .20):
        flagged = prob >= threshold
        rows.append(dict(model=name, average_precision=ap, threshold=threshold,
            accuracy=accuracy_score(y, flagged), recall=recall_score(y, flagged),
            precision=precision_score(y, flagged) if flagged.any() else float('nan'),
            flagged=int(flagged.sum())))
results = pd.DataFrame(rows).sort_values(['average_precision', 'threshold'], ascending=[False, True])
print(results.round(4).to_string(index=False))
results.to_csv(root / 'nhanes_development_comparison.csv', index=False)
