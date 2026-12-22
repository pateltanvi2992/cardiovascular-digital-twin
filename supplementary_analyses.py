"""Extra analyses for the digital-twin manuscript.

Usage (from the repository root, next to twin_engine.py and twin_validation.py):
    python supplementary_analyses.py path/to/framingham.csv

Prints and writes supplementary_results.json:
  A. Check that the refitted model equals models/heart_model.json
  B. Held-out test metrics with 95% bootstrap CIs, calibration, net benefit, subgroups
  C. Simulation: twin vs simple averages, for tracking and for a 30-day forecast
Also writes figure2_internal_validation.png (needs matplotlib).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import twin_engine as te
import twin_validation as tv

HERE = Path(te.__file__).resolve().parent
B = 1000
out = {}


def fit(X, y):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.01, max_iter=5000)).fit(X, y)


def calibration(y, p):
    """(slope, calibration-in-the-large) on the logit scale."""
    l = np.log(p / (1 - p))
    nll = lambda a, b: np.sum(np.logaddexp(0, a + b * l) - y * (a + b * l))
    slope = minimize(lambda t: nll(t[0], t[1]), [0, 1]).x[1]
    return slope, minimize(lambda t: nll(t[0], 1), [0]).x[0]


def metrics(y, p, t=0.20):
    d = p >= t
    s, c = calibration(y, p)
    w = t / (1 - t)
    return {"auc": roc_auc_score(y, p), "average_precision": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "recall": d[y == 1].mean(),
            "specificity": (~d)[y == 0].mean(), "precision": y[d].mean(),
            "calibration_slope": s, "calibration_in_the_large": c,
            "net_benefit_model": (d & (y == 1)).mean() - w * (d & (y == 0)).mean(),
            "net_benefit_treat_all": y.mean() - w * (1 - y.mean())}


def boot(fn, n, seed=42):
    rng = np.random.default_rng(seed)
    return pd.DataFrame([fn(rng.integers(0, n, n)) for _ in range(B)]).quantile([.025, .975])


def with_ci(point, ci):
    return {k: [round(float(v), 4), round(float(ci[k].iloc[0]), 4), round(float(ci[k].iloc[1]), 4)]
            for k, v in point.items()}


# ---------------------------------------------------------------- A + B. risk model
df = pd.read_csv(sys.argv[1])
saved = json.loads((HERE / "models" / "heart_model.json").read_text())
X, y = df[saved["features"]].astype(float), df["TenYearCHD"]
full = fit(X, y)
out["max_abs_difference_from_saved_weights"] = float(
    np.abs(full[-1].coef_[0] - saved["weights"]).max())

Xd, Xt, yd, yt = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
yt = yt.to_numpy()
p = fit(Xd, yd).predict_proba(Xt)[:, 1]
out["test_n_events"] = [int(len(yt)), int(yt.sum())]
out["test"] = with_ci(metrics(yt, p), boot(lambda i: metrics(yt[i], p[i]), len(yt)))
out["test_age_only_auc"] = round(roc_auc_score(
    yt, fit(Xd[["age"]], yd).predict_proba(Xt[["age"]])[:, 1]), 3)
out["subgroups"] = {}
for name, g in {"men": Xt.male == 1, "women": Xt.male == 0,
                "under_50": Xt.age < 50, "50_and_over": Xt.age >= 50}.items():
    g = g.to_numpy()
    a, q = yt[g], p[g]
    f = lambda i, a=a, q=q: {"auc": roc_auc_score(a[i], q[i]), "recall": (q[i] >= .2)[a[i] == 1].mean()}
    out["subgroups"][name] = {"n": int(g.sum()), "events": int(a.sum()),
                              **with_ci(f(np.arange(len(a))), boot(f, len(a)))}

# ---------------------------------------------------------------- C. simulation
people = tv.simulate(100, 120, 42)
track, ahead = [], []
for v in ["sysBP", "diaBP", "heartRate"]:
    for pid, _, rd, info in people:
        day = pd.to_datetime(rd["date"])
        z = rd[v].to_numpy(float)
        truth = info["truth"].set_index("date")[f"{v}_true"]
        true = truth.reindex(day).to_numpy()
        gap = day.diff().dt.days.fillna(0).astype(int).to_numpy()
        kf = te.AdaptiveKalman(z[0], *te.NOISE[v])
        level = [z[0]]
        d0 = (day - truth.index[0]).dt.days.to_numpy()
        full_true = truth.to_numpy()
        f30 = []
        for i in range(1, len(z)):
            kf.step(z[i], gap[i])
            level.append(kf.x[0])
            if d0[i] >= 30 and d0[i] + 30 < len(full_true):
                target = full_true[d0[i] + 30]
                f30.append([abs(e - target) for e in (kf.x[0] + 30 * kf.x[1], kf.x[0],
                                                      z[max(0, i - 6):i + 1].mean(), z[i])])
        s = pd.Series(z)
        est = {"single_reading": z, "twin": np.array(level),
               "mean_7": s.rolling(7, min_periods=1).mean().to_numpy(),
               "mean_14": s.rolling(14, min_periods=1).mean().to_numpy(),
               "ewma_0.1": s.ewm(alpha=0.1, adjust=False).mean().to_numpy()}
        track.append({"v": v, **{k: np.abs(e - true)[7:].mean() for k, e in est.items()}})
        ahead.append({"v": v, **dict(zip(["twin_trend", "twin_level_only", "mean_7", "last_reading"],
                                         np.mean(f30, 0)))})
for key, rows in (("tracking_mae_vs_truth", track), ("forecast_30_day_mae_vs_truth", ahead)):
    t = pd.DataFrame(rows)
    out[key] = {}
    for v, g in t.groupby("v"):
        g = g.drop(columns="v").reset_index(drop=True)
        out[key][v] = with_ci(g.mean(), boot(lambda i, g=g: g.iloc[i].mean(), len(g)))

Path("supplementary_results.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

# ---------------------------------------------------------------- figure
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit()
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9, "axes.labelsize": 9, "axes.titlelocation": "left"})
fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 3.1), layout="constrained")
fpr, tpr, _ = roc_curve(yt, p)
r = out["test"]
a.plot([0, 1], [0, 1], "--", color="#6B6B6B", lw=1)
a.plot(fpr, tpr, color="#1F5FA8", lw=1.8)
a.plot(1 - r["specificity"][0], r["recall"][0], "o", ms=7, mfc="white", mec="#1F5FA8", mew=1.8, clip_on=False)
a.annotate("20% risk threshold", (1 - r["specificity"][0], r["recall"][0]), (0.46, 0.30),
           arrowprops=dict(arrowstyle="-", color="#6B6B6B", lw=.8, shrinkB=5))
a.text(0.97, 0.05, "AUC {:.3f} ({:.3f} to {:.3f})".format(*r["auc"]), ha="right")
a.set(xlabel="1 − specificity", ylabel="Sensitivity (recall)", title="Discrimination is moderate",
      xlim=(-.02, 1.02), ylim=(-.02, 1.02))
q = pd.qcut(p, 10, labels=False)
t = pd.DataFrame({"q": q, "p": p, "y": yt}).groupby("q").agg(p=("p", "mean"), o=("y", "mean"), n=("y", "size"))
z = 1.96
c = (t.o + z**2 / (2 * t.n)) / (1 + z**2 / t.n)                      # Wilson 95% interval
h = z * np.sqrt(t.o * (1 - t.o) / t.n + z**2 / (4 * t.n**2)) / (1 + z**2 / t.n)
b.plot([0, .5], [0, .5], "--", color="#6B6B6B", lw=1)
b.text(.47, .485, "ideal", ha="right", color="#555555")
b.errorbar(t.p, t.o, yerr=[(t.o - (c - h)).clip(lower=0), (c + h - t.o).clip(lower=0)], fmt="o", ms=5,
           color="#1F5FA8", elinewidth=1)
b.text(.49, .02, "Slope {:.2f} ({:.2f} to {:.2f})".format(*r["calibration_slope"]), ha="right")
b.set(xlabel="Mean predicted 10-year CHD risk", ylabel="Observed proportion with CHD",
      title="Predicted and observed risk agree on average", xlim=(0, .5), ylim=(0, .52))
for ax, l in ((a, "a"), (b, "b")):
    ax.text(-.17, 1.05, l, transform=ax.transAxes, fontweight="bold", fontsize=11)
fig.savefig("figure2_internal_validation.png", dpi=300)
