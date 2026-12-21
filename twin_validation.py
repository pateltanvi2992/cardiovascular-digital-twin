"""Validate the digital twin (twin_engine.HeartTwin, unchanged) on three data sources.

Usage:
    python twin_validation.py sim                              # simulated users, known truth
    python twin_validation.py sim --users 200 --days 180
    python twin_validation.py pmdata path/to/pmdata            # real Fitbit resting heart rate
    python twin_validation.py framingham-long path/to/frmgham2.csv   # real exams, years apart

Every source is turned into the app's own format (a profile + daily readings)
and replayed through HeartTwin exactly as the app does. Then:

  Self-correction (all sources): the twin's one-step-ahead prediction error,
    compared with two simple baselines:
      last value  = "tomorrow equals today"
      7-reading mean = average of the previous 7 readings
  Truth recovery (sim only): the twin's estimate of the TRUE value vs the raw
    reading's error, since a simulation knows the truth.
  Action effects (sim only): the change HeartTwin.action_effects() reports
    vs the true simulated effect, for a real action ("low_salt") and a
    no-effect action ("placebo") to check false alarms.

Outputs go to results/: twin_<source>_per_person.csv, twin_<source>_summary.json
and, for sim, twin_sim_example.png (one user: readings, twin, truth).

Sources
  PMData: https://datasets.simula.no/pmdata (16 people, ~5 months, Fitbit).
          Uses each pXX/fitbit/resting_heart_rate.json. Licence CC BY-NC 4.0.
  Framingham longitudinal: the BioLINCC teaching dataset (frmgham2.csv, up to
          3 exams per person, about 6 years apart). Free on request; BioLINCC says
          teaching datasets are not for publication, so use it for development.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from twin_engine import DAILY, SLOW, HeartTwin, load_model   # noqa: E402

OUT_DIR = HERE / "results"
VARS = DAILY + SLOW


# ------------------------------------------------------------------ scoring
def score_history(h):
    """One-step errors of the twin vs baselines, per variable, from HeartTwin.history."""
    rows = {}
    for v in VARS:
        if f"{v}_pred" not in h:
            continue
        d = h[["date", f"{v}_real", f"{v}_pred"]].dropna(subset=[f"{v}_real"])
        real = d[f"{v}_real"]
        last = real.shift(1)
        mean7 = real.shift(1).rolling(7, min_periods=1).mean()
        ok = d[f"{v}_pred"].notna() & last.notna()
        if ok.sum() == 0:
            continue
        rows[v] = {
            "n_predictions": int(ok.sum()),
            "twin_mae": float((real - d[f"{v}_pred"])[ok].abs().mean()),
            "last_value_mae": float((real - last)[ok].abs().mean()),
            "mean7_mae": float((real - mean7)[ok].abs().mean()),
        }
    return rows


def run_people(people, bundle, label):
    """people: list of (person_id, profile, readings, extra) -> per-person table."""
    out = []
    for i, (pid, profile, readings, extra) in enumerate(people, 1):
        twin = HeartTwin(dict(profile), readings, bundle)
        for v, s in score_history(twin.history).items():
            out.append({"source": label, "person": pid, "variable": v, **s})
        if extra is not None:
            extra(pid, twin, out)
        if i % 25 == 0 or i == len(people):
            print(f"  {i}/{len(people)} people replayed", flush=True)
    return pd.DataFrame(out)


def summarise(df):
    """Pooled error per variable (weighted by number of predictions)."""
    res = {}
    for v, g in df[df["variable"].isin(VARS)].groupby("variable"):
        w = g["n_predictions"]
        r = {"people": int(g["person"].nunique()), "predictions": int(w.sum())}
        for k in ["twin_mae", "last_value_mae", "mean7_mae"]:
            r[k] = round(float(np.average(g[k], weights=w)), 3)
        r["twin_beats_last_value_in_%_people"] = round(
            float((g["twin_mae"] < g["last_value_mae"]).mean() * 100), 1)
        res[v] = r
    return res


def print_table(summary, title):
    print(f"\n{title}")
    print(f"  {'variable':<10}{'people':>7}{'preds':>8}{'twin':>9}{'last':>9}{'mean7':>9}"
          f"{'twin<last':>11}")
    for v, r in summary.items():
        print(f"  {v:<10}{r['people']:>7}{r['predictions']:>8}{r['twin_mae']:>9.2f}"
              f"{r['last_value_mae']:>9.2f}{r['mean7_mae']:>9.2f}"
              f"{r['twin_beats_last_value_in_%_people']:>10.0f}%")
    print("  (mean absolute one-step error; lower is better)")


# ------------------------------------------------------------------ 1. simulation
def simulate(n_users, n_days, seed, missing=0.15, action_day=60, ramp=14):
    """Users with a known true BP/HR path, noisy readings, skipped days and an action."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-01-01")
    people = []
    for u in range(n_users):
        t = np.arange(n_days)
        base = {"sysBP": rng.normal(128, 14), "diaBP": rng.normal(80, 9),
                "heartRate": rng.normal(72, 8)}
        drift = {"sysBP": rng.normal(0, 0.03), "diaBP": rng.normal(0, 0.02),
                 "heartRate": rng.normal(0, 0.02)}                  # per day
        walk_sd = {"sysBP": 0.4, "diaBP": 0.3, "heartRate": 0.3}    # slow true change
        noise_sd = {"sysBP": 7.0, "diaBP": 5.0, "heartRate": 5.0}   # day-to-day + device
        real_action = u % 2 == 0
        effect_sys = -rng.uniform(3, 8) if real_action else 0.0
        ramp_in = np.clip((t - action_day + 1) / ramp, 0, 1)
        truth, reading = {}, {}
        for v in ["sysBP", "diaBP", "heartRate"]:
            walk = np.cumsum(rng.normal(0, walk_sd[v], n_days))
            eff = {"sysBP": effect_sys, "diaBP": effect_sys / 2, "heartRate": 0.0}[v]
            truth[v] = base[v] + drift[v] * t + walk + eff * ramp_in
            reading[v] = truth[v] + rng.normal(0, noise_sd[v], n_days)
        bmi_true = rng.normal(27, 4) + np.cumsum(rng.normal(0, 0.01, n_days))
        keep = rng.random(n_days) > missing
        keep[:3] = True
        rows = []
        for d in np.where(keep)[0]:
            r = {"date": (start + pd.Timedelta(days=int(d))).strftime("%Y-%m-%d"),
                 "sysBP": round(reading["sysBP"][d]), "diaBP": round(reading["diaBP"][d]),
                 "heartRate": round(reading["heartRate"][d]),
                 "BMI": round(bmi_true[d] + rng.normal(0, 0.3), 1) if d % 7 == 0 else None,
                 "action": ("low_salt" if real_action else "placebo") if d >= action_day
                 else None}
            rows.append(r)
        profile = {"male": int(rng.random() < 0.5), "birth_year": int(rng.integers(1950, 1990)),
                   "currentSmoker": int(rng.random() < 0.15), "BPMeds": 0, "diabetes": 0,
                   "prevalentStroke": 0, "prevalentHyp": int(base["sysBP"] > 140)}
        profile["cigsPerDay"] = 10 if profile["currentSmoker"] else 0
        truth_df = pd.DataFrame({"date": [start + pd.Timedelta(days=int(d)) for d in t],
                                 **{f"{v}_true": truth[v] for v in truth}})
        people.append((f"sim{u:03d}", profile, pd.DataFrame(rows),
                       {"truth": truth_df, "effect_sys": effect_sys,
                        "action": "low_salt" if real_action else "placebo"}))
    return people


def sim_extra(truths):
    def extra(pid, twin, out):
        info = truths[pid]
        h = twin.history.merge(info["truth"], on="date", how="left")
        for v in ["sysBP", "diaBP", "heartRate"]:
            d = h.dropna(subset=[f"{v}_real"]).iloc[7:]          # after a 1-week warm-up
            out.append({"source": "sim", "person": pid, "variable": f"{v}_vs_truth",
                        "reading_error": float((d[f"{v}_real"] - d[f"{v}_true"]).abs().mean()),
                        "twin_error": float((d[f"{v}_twin"] - d[f"{v}_true"]).abs().mean())})
        eff = {e["action"]: e for e in twin.action_effects()}
        e = eff.get(info["action"])
        out.append({"source": "sim", "person": pid, "variable": "action",
                    "action": info["action"], "true_sysBP_effect": info["effect_sys"],
                    "estimated_sysBP_change": e["sysBP_change"] if e else np.nan})
    return extra


def sim_report(df):
    t = df[df["variable"].str.endswith("_vs_truth", na=False)]
    truth = {}
    for v, g in t.groupby("variable"):
        truth[v.replace("_vs_truth", "")] = {
            "reading_error_mmHg_or_bpm": round(float(g["reading_error"].mean()), 2),
            "twin_error": round(float(g["twin_error"].mean()), 2),
            "noise_removed_%": round(float((1 - g["twin_error"].mean()
                                            / g["reading_error"].mean()) * 100), 1)}
    a = df[df["variable"] == "action"]
    act = {}
    for name, g in a.groupby("action"):
        err = g["estimated_sysBP_change"] - g["true_sysBP_effect"]
        act[name] = {"users": int(len(g)),
                     "mean_true_effect": round(float(g["true_sysBP_effect"].mean()), 2),
                     "mean_estimated_change": round(float(g["estimated_sysBP_change"].mean()), 2),
                     "mean_abs_error": round(float(err.abs().mean()), 2),
                     "reported_drop_>=3mmHg_%": round(float(
                         (g["estimated_sysBP_change"] <= -3).mean() * 100), 1)}
    return truth, act


def sim_plot(people, bundle, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    pid, profile, readings, info = people[0]
    twin = HeartTwin(dict(profile), readings, bundle)
    h = twin.history
    fig, ax = plt.subplots(figsize=(7, 3.4), dpi=150)
    ax.plot(info["truth"]["date"], info["truth"]["sysBP_true"], color="0.2", lw=1.5,
            label="true value (simulated)")
    ax.plot(h["date"], h["sysBP_real"], "o", ms=2.5, color="#9bb7d4", label="readings")
    ax.plot(h["date"], h["sysBP_twin"], color="#d9822b", lw=1.5, label="twin estimate")
    start = h.loc[h["action"].fillna("").astype(str).str.len() > 0, "date"]
    if len(start):
        ax.axvline(start.iloc[0], color="0.5", ls="--", lw=1)
        ax.text(start.iloc[0], ax.get_ylim()[1], f" {info['action']} starts",
                va="top", fontsize=8, color="0.3")
    ax.set_ylabel("Systolic BP (mmHg)")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower left")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


# ------------------------------------------------------------------ 2. PMData
def _rhr_value(entry):
    v = entry.get("value")
    if isinstance(v, dict):
        v = v.get("value")
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if 25 <= v <= 150 else None          # 0 = no data in PMData


def load_pmdata(folder):
    folder = Path(folder)
    files = sorted(folder.glob("**/resting_heart_rate.json"))
    if not files:
        sys.exit(f"No resting_heart_rate.json found under {folder}. "
                 "Download PMData from https://datasets.simula.no/pmdata and unzip it.")
    people = []
    for f in files:
        pid = next((p for p in f.parts if p.lower().startswith("p") and p[1:].isdigit()),
                   f.parent.parent.name)
        entries = json.loads(f.read_text(encoding="utf-8"))
        rows = []
        for e in entries:
            v = _rhr_value(e)
            date = pd.to_datetime(e.get("dateTime"), errors="coerce")
            if v is not None and pd.notna(date):
                rows.append({"date": date.strftime("%Y-%m-%d"), "heartRate": round(v, 1)})
        r = pd.DataFrame(rows).drop_duplicates("date").sort_values("date")
        if len(r) >= 10:
            people.append((pid, {}, r.reset_index(drop=True), None))
    print(f"PMData: {len(people)} people with >= 10 days of resting heart rate")
    return people


# ------------------------------------------------------------------ 3. Framingham exams
def load_framingham_long(csv, max_people, seed):
    df = pd.read_csv(csv)
    df.columns = [c.upper() for c in df.columns]
    need = ["RANDID", "PERIOD", "TIME", "SYSBP", "DIABP"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        sys.exit(f"{csv} lacks {miss}; expected the BioLINCC Framingham teaching dataset.")
    ids = df.groupby("RANDID")["PERIOD"].nunique()
    ids = ids[ids >= 2].index.to_numpy()
    rng = np.random.default_rng(seed)
    if max_people and len(ids) > max_people:
        ids = rng.choice(ids, max_people, replace=False)
    base = pd.Timestamp("1956-01-01")
    m = {"SYSBP": "sysBP", "DIABP": "diaBP", "HEARTRTE": "heartRate", "BMI": "BMI",
         "TOTCHOL": "totChol", "GLUCOSE": "glucose", "CIGPDAY": "cigsPerDay"}
    people = []
    for pid, g in df[df["RANDID"].isin(ids)].sort_values(["RANDID", "TIME"]).groupby("RANDID"):
        first = g.iloc[0]
        r = pd.DataFrame({"date": [(base + pd.Timedelta(days=int(t))).strftime("%Y-%m-%d")
                                   for t in g["TIME"]]})
        for src, dst in m.items():
            if src in g:
                r[dst] = g[src].to_numpy()
        profile = {"male": int(first.get("SEX", 1) == 1),
                   "birth_year": int(base.year - first.get("AGE", 50)),
                   "BPMeds": int(first.get("BPMEDS", 0) == 1),
                   "diabetes": int(first.get("DIABETES", 0) == 1),
                   "prevalentStroke": int(first.get("PREVSTRK", 0) == 1),
                   "prevalentHyp": int(first.get("PREVHYP", 0) == 1),
                   "currentSmoker": int(first.get("CURSMOKE", 0) == 1)}
        people.append((str(pid), profile, r, None))
    print(f"Framingham longitudinal: {len(people)} people with >= 2 exams")
    return people


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", choices=["sim", "pmdata", "framingham-long"])
    ap.add_argument("path", nargs="?", help="PMData folder or frmgham2.csv")
    ap.add_argument("--users", type=int, default=100, help="sim: number of users")
    ap.add_argument("--days", type=int, default=120, help="sim: days per user")
    ap.add_argument("--max-people", type=int, default=500,
                    help="framingham-long: random sample size (0 = all; slow)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.source != "sim" and not a.path:
        ap.error(f"{a.source} needs a path")

    bundle = load_model()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = a.source.replace("-", "_")
    summary = {"source": a.source}

    if a.source == "sim":
        people = simulate(a.users, a.days, a.seed)
        truths = {pid: info for pid, _, _, info in people}
        runs = [(pid, prof, r, sim_extra(truths)) for pid, prof, r, _ in people]
        print(f"Simulation: {a.users} users x {a.days} days (seed {a.seed})")
        df = run_people(runs, bundle, "sim")
        summary["settings"] = {"users": a.users, "days": a.days, "seed": a.seed,
                               "missing_days": 0.15, "action_day": 60}
        summary["truth_recovery"], summary["action_effects"] = sim_report(df)
        png = sim_plot(people, bundle, OUT_DIR / "twin_sim_example.png")
    elif a.source == "pmdata":
        df = run_people(load_pmdata(a.path), bundle, "pmdata")
        png = None
    else:
        df = run_people(load_framingham_long(a.path, a.max_people, a.seed), bundle,
                        "framingham_long")
        png = None

    summary["self_correction"] = summarise(df)
    df.to_csv(OUT_DIR / f"twin_{tag}_per_person.csv", index=False)
    (OUT_DIR / f"twin_{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print_table(summary["self_correction"], f"Self-correction ({a.source})")
    if a.source == "sim":
        print("\nTruth recovery (mean absolute error vs the true value, after week 1)")
        for v, r in summary["truth_recovery"].items():
            print(f"  {v:<10} reading {r['reading_error_mmHg_or_bpm']:>5.2f}   twin "
                  f"{r['twin_error']:>5.2f}   noise removed {r['noise_removed_%']:>5.1f}%")
        print("\nAction effects (systolic BP, HeartTwin.action_effects)")
        for k, r in summary["action_effects"].items():
            print(f"  {k:<9} users {r['users']:>3}  true {r['mean_true_effect']:>6.2f}  "
                  f"estimated {r['mean_estimated_change']:>6.2f}  abs error "
                  f"{r['mean_abs_error']:>5.2f}  reported drop >=3: "
                  f"{r['reported_drop_>=3mmHg_%']:.0f}%")
    print(f"\nSaved results/twin_{tag}_summary.json, results/twin_{tag}_per_person.csv"
          + (f" and {png.name}" if png else ""))


if __name__ == "__main__":
    main()
