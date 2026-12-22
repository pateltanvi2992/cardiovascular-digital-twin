"""Build an NHANES (CDC) dataset in the SAME column format as data/framingham.csv.

Usage:
    python nhanes_to_framingham.py                      # cycles 1999-2008 -> data/nhanes.csv
    python nhanes_to_framingham.py --cycles all         # all 1999-2018 cycles
    python nhanes_to_framingham.py --outcome cvd        # heart OR stroke death

What it does
  1. Downloads the NHANES public files (demographics, blood pressure, body
     measures, cholesterol, glucose, smoking, BP/diabetes/medical questionnaires)
     and the 2019 public-use Linked Mortality File (LMF) for each cycle.
     Files are cached in data/nhanes_raw/, so they download only once.
  2. Renames everything to the Framingham columns your model already uses.
  3. Builds the outcome column TenYearCHD:
        1 = died of heart disease (UCOD_LEADING = 001) within 120 months of the exam
        0 = alive at 120 months, or died of another cause within 120 months
     People still alive but followed for < 120 months are dropped (unknown outcome).
     NOTE: this is heart-disease DEATH, not every CHD event as in Framingham.
  4. Keeps ages 32-70 (the Framingham training range) and removes people who
     already reported coronary heart disease, angina or a heart attack.

The output works with both existing scripts, unchanged:
    python validate_external.py data/nhanes.csv     # test the saved model
    python train_model.py data/nhanes.csv --output-dir models_nhanes   # train on NHANES

Public-use LMF: some follow-up times and causes of death are perturbed by NCHS
to protect privacy. Survey weights (WTMEC2YR) are kept but not used by default.
"""
import argparse
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE / "data" / "nhanes_raw"
XPT_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}.xpt"
LMF_URL = ("https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/"
           "NHANES_{y1}_{y2}_MORT_2019_PUBLIC.dat")

# cycle start year -> (file suffix, cholesterol file, glucose file)
CYCLES = {
    1999: ("", "LAB13", "LAB10AM"),
    2001: ("_B", "L13_B", "L10AM_B"),
    2003: ("_C", "L13_C", "L10AM_C"),
    2005: ("_D", "TCHOL_D", "GLU_D"),
    2007: ("_E", "TCHOL_E", "GLU_E"),
    2009: ("_F", "TCHOL_F", "GLU_F"),
    2011: ("_G", "TCHOL_G", "GLU_G"),
    2013: ("_H", "TCHOL_H", "GLU_H"),
    2015: ("_I", "TCHOL_I", "GLU_I"),
    2017: ("_J", "TCHOL_J", "GLU_J"),
}
DEFAULT_CYCLES = [1999, 2001, 2003, 2005, 2007]     # all have >= 10 years of follow-up
QUESTIONNAIRES = ["DEMO", "BPX", "BMX", "SMQ", "BPQ", "DIQ", "MCQ"]
FRAMINGHAM_COLUMNS = ["male", "age", "education", "currentSmoker", "cigsPerDay", "BPMeds",
                      "prevalentStroke", "prevalentHyp", "diabetes", "totChol", "sysBP",
                      "diaBP", "BMI", "heartRate", "glucose", "TenYearCHD"]
FOLLOW_UP_MONTHS = 120


# ----------------------------------------------------------------- download
def _fetch(url, path):
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "heart-twin-research/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    if data[:15].lower().startswith(b"<!doctype html") or data[:6].lower() == b"<html>":
        raise ValueError("server returned a web page, not a data file")
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)
    return path


def read_xpt(year, name):
    path = RAW_DIR / str(year) / f"{name}.xpt"
    try:
        _fetch(XPT_URL.format(year=year, name=name), path)
        df = pd.read_sas(path, format="xport", encoding="latin-1")
    except Exception as e:                       # keep going: column becomes missing
        print(f"  WARNING: {year} {name} not available ({e}); its columns will be missing")
        return pd.DataFrame(columns=["SEQN"])
    df.columns = [c.upper() for c in df.columns]
    df["SEQN"] = df["SEQN"].astype(int)
    return df


def read_lmf(year):
    y1, y2 = year, year + 1
    path = RAW_DIR / "mortality" / f"NHANES_{y1}_{y2}_MORT_2019_PUBLIC.dat"
    _fetch(LMF_URL.format(y1=y1, y2=y2), path)
    # Column positions from the NCHS 2019 public-use LMF layout (1-based, inclusive)
    colspecs = [(0, 6), (14, 15), (15, 16), (16, 19), (42, 45), (45, 48)]
    names = ["SEQN", "ELIGSTAT", "MORTSTAT", "UCOD_LEADING", "PERMTH_INT", "PERMTH_EXM"]
    df = pd.read_fwf(path, colspecs=colspecs, names=names, na_values=["", "."], dtype=str)
    for c in names:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["SEQN"] = df["SEQN"].astype(int)
    return df


# ----------------------------------------------------------------- recode
def yes_no(s):
    """NHANES 1 = yes, 2 = no; 7/9 (refused / don't know) -> missing."""
    return s.map({1: 1.0, 2: 0.0})


def first_col(df, *names):
    for n in names:
        if n in df.columns:
            return df[n]
    return pd.Series(np.nan, index=df.index)


def mean_reading(df, prefix, n=4):
    cols = [f"{prefix}{i}" for i in range(1, n + 1) if f"{prefix}{i}" in df.columns]
    if not cols:
        return pd.Series(np.nan, index=df.index)
    vals = df[cols].where(df[cols] > 0)          # 0 mmHg diastolic = not measurable
    return vals.mean(axis=1)


def to_framingham(m):
    """Map one merged NHANES table (one row per person) to Framingham columns."""
    out = pd.DataFrame(index=m.index)
    out["SEQN"] = m["SEQN"]
    out["male"] = (first_col(m, "RIAGENDR") == 1).astype(float)
    out["age"] = first_col(m, "RIDAGEYR")
    # Framingham education 1-4; NHANES DMDEDUC2 1-5 (7/9 missing). Not a model feature.
    out["education"] = first_col(m, "DMDEDUC2").map({1: 1, 2: 1, 3: 2, 4: 3, 5: 4})

    ever = yes_no(first_col(m, "SMQ020"))
    now = first_col(m, "SMQ040").map({1: 1.0, 2: 1.0, 3: 0.0})
    smoker = np.where(ever == 0, 0.0, now)
    out["currentSmoker"] = smoker
    cigs = first_col(m, "SMD650", "SMD070").where(lambda s: s < 777)
    out["cigsPerDay"] = np.where(out["currentSmoker"] == 0, 0.0, cigs)

    hyp = yes_no(first_col(m, "BPQ020"))
    told_meds = yes_no(first_col(m, "BPQ040A"))
    taking = yes_no(first_col(m, "BPQ050A"))
    bpmeds = taking.copy()
    bpmeds[(hyp == 0) | (told_meds == 0)] = 0.0
    out["BPMeds"] = bpmeds
    out["prevalentHyp"] = hyp
    out["prevalentStroke"] = yes_no(first_col(m, "MCQ160F"))
    out["diabetes"] = first_col(m, "DIQ010").map({1: 1.0, 2: 0.0, 3: 0.0})

    out["totChol"] = first_col(m, "LBXTC")
    out["sysBP"] = mean_reading(m, "BPXSY")
    out["diaBP"] = mean_reading(m, "BPXDI")
    out["BMI"] = first_col(m, "BMXBMI")
    out["heartRate"] = first_col(m, "BPXPLS")
    out["glucose"] = first_col(m, "LBXGLU")

    # already had coronary disease, angina or heart attack -> excluded later
    prior = pd.concat([yes_no(first_col(m, c)) for c in ["MCQ160C", "MCQ160D", "MCQ160E"]],
                      axis=1)
    out["prior_chd"] = (prior == 1).any(axis=1)
    out["survey_weight_2yr"] = first_col(m, "WTMEC2YR")
    for c in ["ELIGSTAT", "MORTSTAT", "UCOD_LEADING", "PERMTH_EXM"]:
        out[c] = first_col(m, c)
    return out


def add_outcome(df, causes):
    """TenYearCHD from the linked mortality file; drops people with unknown outcome."""
    eligible = df["ELIGSTAT"] == 1
    died = df["MORTSTAT"] == 1
    months = df["PERMTH_EXM"]
    within = months <= FOLLOW_UP_MONTHS
    event = eligible & died & within & df["UCOD_LEADING"].isin(causes)
    known = eligible & months.notna() & ((died & within) | (months >= FOLLOW_UP_MONTHS))
    df = df.assign(TenYearCHD=event.astype(int))
    return df[known].copy(), int((eligible & ~known).sum())


def build(cycles, age_min, age_max, causes):
    frames = []
    for year in cycles:
        suffix, chol, glu = CYCLES[year]
        print(f"NHANES {year}-{year + 1}", flush=True)
        tables = [read_xpt(year, q + suffix) for q in QUESTIONNAIRES]
        tables += [read_xpt(year, chol), read_xpt(year, glu), read_lmf(year)]
        m = tables[0]
        if m.empty:
            print(f"  skipping {year}: demographics file missing")
            continue
        for t in tables[1:]:
            keep = [c for c in t.columns if c == "SEQN" or c not in m.columns]
            m = m.merge(t[keep], on="SEQN", how="left")
        f = to_framingham(m)
        f["cycle"] = f"{year}-{year + 1}"
        frames.append(f)
    if not frames:
        sys.exit("No NHANES cycles could be read.")
    df = pd.concat(frames, ignore_index=True)

    steps = [("all participants", len(df))]
    df = df[df["age"].between(age_min, age_max)]
    steps.append((f"age {age_min}-{age_max}", len(df)))
    df = df[~df["prior_chd"]]
    steps.append(("no prior CHD/angina/heart attack", len(df)))
    df = df[df["sysBP"].notna() & df["totChol"].notna()]
    steps.append(("BP and cholesterol measured", len(df)))
    df, unknown = add_outcome(df, causes)
    steps.append((f"10-year outcome known ({unknown} censored early, dropped)", len(df)))
    return df, steps


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cycles", default="1999-2008",
                   help="'1999-2008' (default), 'all', or start years like 1999,2001")
    p.add_argument("--outcome", choices=["heart", "cvd"], default="heart",
                   help="heart = heart-disease death (UCOD 001); cvd = heart or stroke (001, 005)")
    p.add_argument("--age-min", type=int, default=32)
    p.add_argument("--age-max", type=int, default=70)
    p.add_argument("--out", type=Path, default=HERE / "data" / "nhanes.csv")
    a = p.parse_args()

    if a.cycles == "1999-2008":
        cycles = DEFAULT_CYCLES
    elif a.cycles == "all":
        cycles = list(CYCLES)
    else:
        cycles = [int(x) for x in a.cycles.split(",")]
    causes = [1] if a.outcome == "heart" else [1, 5]
    if a.outcome == "cvd" and any(c >= 2015 for c in cycles):
        print("WARNING: the public LMF has no stroke cause (005) for 2015-2018; "
              "those deaths count as 'other'.")
    if any(c >= 2009 for c in cycles):
        print("NOTE: cycles from 2009 on have < 10 years of follow-up for many people; "
              "survivors followed < 120 months are dropped, which raises the event rate.")

    df, steps = build(cycles, a.age_min, a.age_max, causes)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    extra = ["SEQN", "cycle", "survey_weight_2yr", "PERMTH_EXM", "UCOD_LEADING"]
    df[FRAMINGHAM_COLUMNS + extra].to_csv(a.out, index=False)

    print("\nRows kept at each step:")
    for label, n in steps:
        print(f"  {n:>7,}  {label}")
    n, ev = len(df), int(df["TenYearCHD"].sum())
    print(f"\nSaved {a.out}")
    print(f"  people: {n:,}   events: {ev:,}   event rate: {ev / max(n, 1):.3f}")
    print("  missing values per column:")
    miss = df[FRAMINGHAM_COLUMNS[:-1]].isna().mean().sort_values(ascending=False)
    for c, v in miss[miss > 0].items():
        print(f"    {c:<16} {v:.1%}")
    print("\nNext: python validate_external.py", a.out)


if __name__ == "__main__":
    main()
