# 🫀 Heart Digital Twin

A personal heart digital twin that runs on your own computer.

- **Prediction model**: learns 10-year heart disease risk from the Framingham Heart Study.
- **Your database**: your profile and daily readings, in a NoSQL JSON file by default (or SQLite / MySQL). This is the real you.
- **The twin**: syncs with your readings every day, predicts your next reading, corrects itself, forecasts your trend, and measures whether your actions (like eating less salt) actually worked for you.
- **Dashboard**: a dark blue Streamlit app.

> Educational project. Not a medical device and not medical advice.

---

## 1. Install (once)

Install Python 3.10 or newer from python.org. Then open a terminal in this folder:

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac / Linux:
source venv/bin/activate

pip install -r requirements.txt
```

## 2. Get the data and train the model (once)

1. Download the Framingham dataset from Kaggle (search "Framingham heart study dataset"). The file is `framingham.csv`.
2. Put it in the `data` folder: `data/framingham.csv`
3. Train:

```bash
python train_model.py data/framingham.csv
```

This prints the model's quality (AUC, recall) and saves `models/heart_model.joblib`.

## 2b. Where your data is stored

Set `DB_TYPE` in `config.py`:

| DB_TYPE | Type | Needs a server? | Your data file |
|---|---|---|---|
| `"nosql"` **(default)** | NoSQL document database (TinyDB) | No | `data/my_heart.json` |
| `"sqlite"` | SQL database (SQLite) | No | `data/my_heart.db` |
| `"mysql"` | SQL server (MySQL / MariaDB) | **Yes** | on the server |

**NoSQL (default):** nothing to set up. Each reading is saved as a JSON document, like:
```json
{"date": "2026-11-15", "sysBP": 128, "diaBP": 82, "heartRate": 70, "action": "low_salt"}
```
To back up your data, copy `data/my_heart.json`.

**MySQL** (only if you have a running MySQL server, e.g. WAMP/XAMPP or one your IT team provides):
1. In MySQL Workbench, open your *working* connection tile, then in that tab go to *File → Open SQL Script →* `setup_mysql.sql` and click ⚡.
2. In `config.py`: set `DB_TYPE = "mysql"` and copy the host, port, user and password from that connection (right-click the tile → *Edit Connection*).
3. The server must be running whenever you use the app.

The sidebar shows which database is in use. Data doesn't move automatically when you switch: use **My Data → Download as CSV** first, then **Import** after switching.

## 3. Start the dashboard

```bash
python -m streamlit run app.py
```

Your browser opens at http://localhost:8501.

## 4. Use it

| Page | What it does |
|---|---|
| **My Profile** | Fill in once: sex, birth year, smoking, diabetes, BP medicine... |
| **Daily Reading** | Add your BP and heart rate every day. Optional: BMI, cholesterol, glucose. Write an **action** (e.g. `low_salt`) while you're trying something. |
| **My Twin** | The digital twin dashboard: real you vs twin, forecast, risk, self-correction, what-if lab, action results |
| **Risk Predictor** | One-off risk calculator (the model alone, no twin) |
| **My Data** | See, delete, export or import your readings. Has a **demo data** button to try it out. |
| **Model Info** | The model's test scores |

Want to try before entering your own data? Go to **My Data → Load demo data**. To start fresh afterwards, close the app and delete `data/my_heart.json` (or, with MySQL, run `DELETE FROM heart_twin.readings; DELETE FROM heart_twin.profile;` in Workbench).

You can also import readings from a CSV. See `data/readings_template.csv` for the format.

## 5. Validate with more data (new, optional)

These scripts are **additions**. The app, `twin_engine.py` and `train_model.py` are unchanged.

### 5a. Test the risk model on CDC NHANES (free, no application)

```bash
python nhanes_to_framingham.py            # downloads NHANES 1999-2008 + linked mortality -> data/nhanes.csv
python validate_external.py data/nhanes.csv
```

- Downloads happen once (cached in `data/nhanes_raw/`, about 100-200 MB). Use `--cycles all` for 1999-2018.
- **Outcome is different:** `TenYearCHD` = died of heart disease within 10 years (Framingham: any CHD event). Expect a low event rate and predicted risks that are too high; the script reports AUC, calibration and an intercept-recalibrated version.
- Results: `results/external_nhanes.json` and `results/external_nhanes_calibration.png`.
- To train on NHANES instead (without touching the app model): `python train_model.py data/nhanes.csv --output-dir models_nhanes`.

### 5b. Test the digital twin itself

```bash
python twin_validation.py sim                                   # 100 simulated users, true values known
python twin_validation.py pmdata  path/to/pmdata                # real Fitbit resting heart rate (16 people)
python twin_validation.py framingham-long path/to/frmgham2.csv  # real exams ~6 years apart
```

| Source | Tests | Get it |
|---|---|---|
| `sim` | self-correction, recovery of the TRUE value, action detection | built in |
| `pmdata` | self-correction on real daily heart rate | https://datasets.simula.no/pmdata (CC BY-NC 4.0) |
| `framingham-long` | self-correction across real repeated exams | BioLINCC Framingham teaching dataset (free on request; not for publication) |

Each person is replayed through `HeartTwin` exactly as the app does. The twin's one-step-ahead error is compared with
"same as last reading" and "mean of last 7 readings". Results go to `results/twin_<source>_*`.

## How it is a digital twin (not just a predictor)

1. **Real person**: your own readings, stored in your own database.
2. **Sync**: every reading updates the twin's state, so the twin changes as you change.
3. **Self-correction**: each day the twin first *predicts* your reading, then compares it with the real one and corrects itself (an adaptive Kalman filter). After 2 weeks it also learns how noisy *your* readings are. The dashboard compares its accuracy with a simple "same as yesterday" guess.
4. **Decision loop**: test what-ifs on the twin → do it in real life → log the action → the twin measures the real effect on *you*.

## Project files

```
heart_twin_project/
├── train_model.py      # step 1: train the prediction model
├── app.py              # step 2: the dashboard
├── twin_engine.py      # the twin: sync, self-correction, forecast, what-if
├── database.py         # picks the storage chosen in config.py
├── nosql_store.py      # NoSQL storage (TinyDB, one JSON file) - default
├── sql_store.py        # SQL storage (SQLite or MySQL)
├── config.py           # choose: "nosql", "sqlite" or "mysql"
├── setup_mysql.sql     # run once in MySQL Workbench: database + tables + example queries
├── body_diagram.py     # live full-body wireframe figure
├── nhanes_to_framingham.py  # NEW: CDC NHANES -> Framingham-format CSV
├── validate_external.py    # NEW: test the saved model on another dataset
├── twin_validation.py      # NEW: test the twin (simulation, PMData, Framingham exams)
├── requirements.txt
├── .streamlit/config.toml   # dark blue theme
├── data/
│   ├── framingham.csv          # ← you add this
│   ├── readings_template.csv
│   ├── my_heart.json           # your data (NoSQL, default)
│   └── my_heart.db             # only if you choose SQLite
└── models/                     # created by train_model.py
```

## Limits to know

- Framingham predicts **10-year** risk. It won't change much day to day, and that's normal. The daily part of the twin is your BP and heart rate trend.
- The what-if results come from patterns in population data, not proof that a change will cause that exact effect for you. The "Did my actions work?" table is measured on you, but it's still a simple before/after comparison: other things in your life may have changed too.
- If any reading is 180/120 or higher, the app shows a warning. Follow it.
