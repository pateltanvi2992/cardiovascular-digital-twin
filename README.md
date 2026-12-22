# 🫀 Personal Cardiovascular Digital Twin

[![Open GitHub Pages demo](https://img.shields.io/badge/Open_demo-GitHub_Pages-12665F?style=for-the-badge&logo=github&logoColor=white)](https://pateltanvi2992.github.io/cardiovascular-digital-twin/) [![Streamlit setup](https://img.shields.io/badge/Streamlit-Run_dashboard-AC3046?style=for-the-badge&logo=streamlit&logoColor=white)](#run-the-full-dashboard)

[Local installation](#run-the-full-dashboard) · [Research results](#research-results) · [Repository guide](#repository-guide)

| App | URL |
| --- | --- |
| Interactive simulation | https://pateltanvi2992.github.io/cardiovascular-digital-twin/ |
| Full Streamlit dashboard | [Run locally](#run-the-full-dashboard) |

Follow a simulated participant’s blood pressure and resting heart rate over time. The twin updates its estimate after each reading and projects the trend forward. The full dashboard also combines those estimates with a profile to explore modeled 10-year coronary heart disease (CHD) risk.

> **Research and education only.** Use fictitious profiles and readings. The prototype has not been validated for clinical decisions.

## Try it in your browser

Open the [animated dashboard](https://pateltanvi2992.github.io/cardiovascular-digital-twin/) and move **Replay through day** to see the heart and measurement panels update. Choose **Dataset Twins** to explore 30 simulated participants. Scroll down for forecasts and the **What-if lab**. Edits stay in the browser until you reload.

## Explore the Streamlit dashboard

The Streamlit dashboard starts with 75 days of simulated readings. Open **My Twin** to inspect the current estimate, then add a fictional measurement under **Daily Reading** and return to the chart.

| Page | What you can do |
| --- | --- |
| **My Twin** | Explore the animated body diagram, compare readings with estimates, inspect forecasts and try what-if scenarios. |
| **Dataset Twins** | Replay one of 30 simulated participants and compare forecast errors across measurements. |
| **Daily Reading** | Record simulated blood pressure and heart rate, optional measurements and an action label. |
| **Risk Predictor** | Explore a single 10-year CHD risk estimate from a hypothetical profile. |
| **My Profile** | Edit the demographic and clinical inputs used by the twin. |
| **My Data** | Review, delete or download session readings and load demo data. |
| **Model Info** | Review model selection and performance on the held-out test set. |

**Session privacy.** The hosted version uses temporary Streamlit session storage. Reloading the page clears edits and restores the demo. Use **My Data → Download as CSV** to save a copy before reloading.

## How the twin works

1. **Track each measurement.** An adaptive Kalman filter estimates a level and a daily trend for each variable. It compares each new reading with its prediction and adjusts the estimate.
2. **Forecast the next values.** The twin extends the current trend and compares past one-step predictions with a simple baseline that repeats the previous reading.
3. **Estimate risk.** A logistic regression model combines 14 demographic, behavioral and clinical predictors to estimate 10-year CHD risk. New measurements update the inputs while the fitted coefficients stay fixed.
4. **Explore scenarios.** Changing an input shows how the fitted model responds. Weekly comparisons around logged actions describe observed changes. They cannot establish that an action caused the change.

## Run the full dashboard

Use Python 3.12 and Git. The repository includes the fitted model parameters, so you can launch the dashboard without downloading training data or configuring a database.

### Windows PowerShell

```powershell
git clone https://github.com/pateltanvi2992/cardiovascular-digital-twin.git
Set-Location cardiovascular-digital-twin
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### macOS and Linux

```bash
git clone https://github.com/pateltanvi2992/cardiovascular-digital-twin.git
cd cardiovascular-digital-twin
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501) if the browser does not open automatically.

## Training and NHANES analysis

[Training commands and evaluation guide](TRAINING.md) · [Train the model](train_model.py) · [Prepare NHANES](nhanes_to_framingham.py) · [Evaluate the saved model](validate_external.py) · [Compare cutoffs](compare_nhanes.py) · [Compare models](nhanes_models.py) · [Export the model](export_model.py) · [Supplementary analyses](supplementary_analyses.py)

## Research results

The project evaluated the risk model and measurement tracking separately. The following results describe the project analyses, independent of the example shown in the browser.

### Risk prediction

The Framingham-derived cohort included 4,240 participants. Five-fold cross-validation on 3,180 development records selected logistic regression over calibrated histogram gradient boosting using accuracy at a 20% cutoff.

| Measure | Framingham held-out test | NHANES exploratory evaluation |
| --- | ---: | ---: |
| Outcome within 10 years | CHD event | Death from heart disease |
| Participants | 1,060 | 12,612 |
| Events | 161 (15.2%) | 179 (1.42%) |
| AUROC (95% CI) | 0.704 (0.660–0.745) | 0.792 (0.763–0.823) |
| Average precision | 0.295 | 0.061 |
| Brier score | 0.120 | 0.045 |
| Recall at 20% | 45.3% | 70.9% |
| Precision at 20% | 28.7% | 3.7% |

The Framingham model predicted a mean CHD risk of 15.4% in NHANES, where observed heart disease mortality was 1.42%. The different endpoints limit comparisons and preclude using this analysis to validate absolute CHD risk. The rare mortality outcome also makes accuracy alone misleading. Predicting zero deaths would achieve 98.58% accuracy and miss every death.

### Tracking and forecasting

Lower mean absolute error indicates better performance.

| Evaluation | Twin | Comparison |
| --- | ---: | ---: |
| Simulated systolic pressure tracking after week one, 100 users | 1.92 mmHg | 5.65 mmHg for individual readings |
| Simulated systolic pressure, next reading | 6.05 mmHg | 7.97 mmHg for the previous reading |
| PMData resting heart rate, 14 participants and 1,644 forecasts | 1.255 beats/min | 0.907 for the previous reading and 1.338 for the mean of up to seven prior readings |

The twin reduced error in the blood pressure simulation. Repeating the last reading gave the lowest resting heart rate error in PMData. Whether improved tracking leads to better CHD risk estimates remains an open question.

## Repository guide

| Files | Purpose |
| --- | --- |
| [app.py](app.py) and [body_diagram.py](body_diagram.py) | Streamlit pages and animated anatomical display |
| [twin_engine.py](twin_engine.py) and [risk_model.py](risk_model.py) | State estimation, forecasts and logistic regression scoring |
| [database.py](database.py) | Temporary session records |
| [twin_validation.py](twin_validation.py) | Simulation and forecast evaluation |
| [models/heart_model.json](models/heart_model.json) and [models/metrics.json](models/metrics.json) | Fitted model parameters and Framingham test results |
| [train_model.py](train_model.py) and [export_model.py](export_model.py) | Model training, and export of its parameters for the dashboard |
| [nhanes_to_framingham.py](nhanes_to_framingham.py) and [validate_external.py](validate_external.py) | NHANES data preparation and exploratory evaluation |
| [supplementary_analyses.py](supplementary_analyses.py) | Confidence intervals, calibration, subgroups and simple-average comparisons |
| [published_results](published_results) | Summary results reported in the manuscript |
| [requirements.txt](requirements.txt) and [requirements-research.txt](requirements-research.txt) | Dependencies for the dashboard and for the analyses |
| [index.html](index.html) | Self-contained animated GitHub Pages dashboard |

