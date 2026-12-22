# Training and NHANES analysis

Run these commands from the repository root with Python 3.12. The research scripts use separate output folders. The dashboard continues to use its existing JSON parameters.

```powershell
python -m pip install -r requirements-research.txt
```

## Train on Framingham

Place the original 4,240-row Framingham-derived CSV at `data/framingham.csv`. The 14 required predictors appear in `train_model.py`. The binary target is `TenYearCHD`.

```powershell
python train_model.py data/framingham.csv --output-dir models_framingham --metric accuracy --threshold 0.20
```

The script selects a model using development folds, evaluates it on held-out records, then refits the selected model on the full cohort. Use the saved test predictions for internal evaluation.

The published comparison with gradient boosting was reproduced with scikit-learn 1.5 to 1.8. Version 1.9 gives slightly different boosting scores, so `requirements-research.txt` pins 1.7.2. Logistic regression gives the same results in every version tested.

Write the parameters that the dashboard reads:

```powershell
python export_model.py --from-dir models_framingham --to-dir models
```

Reproduce the confidence intervals, calibration plot, subgroup results and simple-average comparisons:

```powershell
python supplementary_analyses.py data/framingham.csv
```

## Evaluate the twin

```powershell
python twin_validation.py sim
python twin_validation.py pmdata path/to/pmdata
```

## Apply the Framingham model to NHANES

Skip the first command if you already have the original converted NHANES CSV. The converter downloads public CDC files and requires an internet connection. If a file fails to download, the converter prints a WARNING and leaves its columns empty. Rerun the command, and use the output only when no WARNING appears.

```powershell
python nhanes_to_framingham.py --cycles 1999-2008 --outcome heart
python validate_external.py data/nhanes.csv --model models_framingham/heart_model.joblib --out-dir results/framingham_external
```

Load only trusted joblib files. The NHANES target encodes death from heart disease within ten years. The Framingham target is incident CHD. Interpret the comparison as exploratory because the outcomes differ. The analyses use unweighted sample estimates.

## Train separately on NHANES

```powershell
python train_model.py data/nhanes.csv --output-dir models_nhanes --metric auc --threshold 0.05
python compare_nhanes.py
python nhanes_models.py
```

Keep the original CSV row order for the saved folds. The first comparison evaluates probability cutoffs. The second compares fixed fractions of the highest-ranked participants. To include additional boosting models, install them with `python -m pip install xgboost lightgbm catboost` and rerun `python nhanes_models.py`.

The comparison tables are development results. Reusing the full NHANES refit on its training cohort cannot estimate independent performance. Keep raw data, fitted joblib files and row-level predictions outside GitHub.
