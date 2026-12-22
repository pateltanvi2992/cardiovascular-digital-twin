"""
The Digital Twin engine.

  1. SYNC          - replays your readings day by day into the twin
  2. SELF-CORRECT  - each day the twin predicts your next reading, sees the
                     real one, and corrects itself (Kalman filter). It also
                     learns how noisy YOUR readings are and re-tunes itself.
  3. RISK          - the trained Framingham model turns the twin's state
                     into a 10-year heart risk
  4. DECIDE        - what-if tests + measuring if your actions really worked
"""
from datetime import date
from pathlib import Path

import json
from risk_model import LogisticModel
import numpy as np
import pandas as pd

MODEL_PATH = Path(__file__).parent / "models" / "heart_model.json"

DAILY = ["sysBP", "diaBP", "heartRate"]       # change day to day
SLOW = ["BMI", "totChol", "glucose"]          # change slowly, measured sometimes
# starting guess of reading noise (variance) and how fast the true value moves
NOISE = {"sysBP": (40, 0.15), "diaBP": (20, 0.08), "heartRate": (25, 0.1),
         "BMI": (0.2, 0.002), "totChol": (150, 0.5), "glucose": (80, 0.3)}


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Run train_model.py, then export_model.py, to create models/heart_model.json.")
    bundle = json.loads(MODEL_PATH.read_text())
    bundle["model"] = LogisticModel(bundle.copy())
    return bundle


class AdaptiveKalman:
    """Tracks the hidden TRUE value + daily trend behind noisy readings.
    Self-tuning: after enough days it estimates your own reading noise."""

    def __init__(self, first, meas_var, level_var):
        self.x = np.array([float(first), 0.0])          # [level, slope/day]
        self.P = np.diag([meas_var, 0.5])
        self.F = np.array([[1.0, 1.0], [0.0, 1.0]])
        self.Q = np.diag([level_var, level_var / 200])
        self.R = meas_var
        self.innov = []                                  # prediction errors
        self.last_pred = None

    def step(self, z, days_gap=1):
        """One day of: predict -> compare with reality -> correct."""
        for _ in range(max(1, days_gap)):
            self.x = self.F @ self.x
            self.P = self.F @ self.P @ self.F.T + self.Q
        pred = self.x[0]
        H = np.array([1.0, 0.0])
        S = H @ self.P @ H + self.R
        K = self.P @ H / S
        err = z - pred
        self.x = self.x + K * err
        self.P = (np.eye(2) - np.outer(K, H)) @ self.P
        self.innov.append(err)
        # self-tuning of measurement noise from recent errors
        if len(self.innov) >= 14:
            est = np.var(self.innov[-30:]) - (H @ self.P @ H)
            self.R = float(np.clip(0.8 * self.R + 0.2 * est, 1e-3, 1e4))
        return pred

    def forecast(self, days):
        return self.x[0] + self.x[1] * np.arange(1, days + 1)


class HeartTwin:
    def __init__(self, profile: dict, readings: pd.DataFrame, bundle=None):
        b = bundle or load_model()
        self.model, self.features, self.medians = b["model"], b["features"], b["medians"]
        self.profile = profile or {}
        self.readings = readings.copy()
        self.filters = {}
        self.history = pd.DataFrame()
        self._sync()

    # ------------------------------------------------ 1+2. sync & self-correct
    def _sync(self):
        rows, last_date = [], {}
        for _, r in self.readings.iterrows():
            d = pd.to_datetime(r["date"])
            e = {"date": d, "action": r.get("action") or ""}
            for v in DAILY + SLOW:
                z = r.get(v)
                if z is None or pd.isna(z):
                    continue
                if v not in self.filters:
                    mv, lv = NOISE[v]
                    self.filters[v] = AdaptiveKalman(z, mv, lv)
                    e[f"{v}_pred"] = np.nan
                else:
                    gap = (d - last_date[v]).days
                    e[f"{v}_pred"] = self.filters[v].step(z, gap)
                last_date[v] = d
                e[f"{v}_real"] = z
                e[f"{v}_twin"] = self.filters[v].x[0]
            if pd.notna(r.get("cigsPerDay")):
                self.profile["cigsPerDay"] = r["cigsPerDay"]
                self.profile["currentSmoker"] = int(r["cigsPerDay"] > 0)
            e["risk"] = self.risk(at=d)
            rows.append(e)
        self.history = pd.DataFrame(rows)
        if not self.history.empty:
            # 7-day smoothed risk, for a calmer trend line
            self.history["risk_smooth"] = self.history["risk"].rolling(7, min_periods=1).mean()

    # ------------------------------------------------ state & risk
    def age(self, at=None):
        by = self.profile.get("birth_year")
        if not by:
            return self.medians["age"]
        at = at or pd.Timestamp(date.today())
        return at.year - int(by)

    def state(self, overrides=None, at=None):
        s = dict(self.medians)                         # unknown -> population median
        for k in self.features:
            if self.profile.get(k) is not None:
                s[k] = self.profile[k]
        s["age"] = self.age(at)
        for v, f in self.filters.items():
            s[v] = f.x[0]
        if overrides:
            s.update(overrides)
        return s

    def risk(self, overrides=None, at=None):
        X = pd.DataFrame([self.state(overrides, at)])[self.features]
        return float(self.model.predict_proba(X)[0, 1])

    # ------------------------------------------------ self-check
    def accuracy(self):
        out = {}
        for v in DAILY:
            if f"{v}_pred" in self.history:
                err = (self.history[f"{v}_real"] - self.history[f"{v}_pred"]).abs().dropna()
                if len(err):
                    first = err.iloc[:14].mean()
                    recent = err.iloc[-14:].mean()
                    naive = self.history[f"{v}_real"].diff().abs().dropna()
                    out[v] = {"avg_error": round(err.mean(), 1),
                              "naive": round(naive.mean(), 1),
                              "first_2wk": round(first, 1),
                              "last_2wk": round(recent, 1),
                              "days": int(len(err))}
        return out

    # ------------------------------------------------ forecast
    def trend_per_month(self, v="sysBP"):
        return self.filters[v].x[1] * 30 if v in self.filters else 0.0

    def forecast(self, days=30):
        future = {v: f.forecast(days)[-1] for v, f in self.filters.items()}
        return future, self.risk(future)

    def forecast_series(self, v="sysBP", days=30):
        if v not in self.filters:
            return pd.DataFrame()
        start = self.history["date"].iloc[-1]
        return pd.DataFrame({"date": pd.date_range(start, periods=days + 1)[1:],
                             "value": self.filters[v].forecast(days)})

    # ------------------------------------------------ decisions
    def action_effects(self, window=7):
        """Compare the week before an action started with its most recent week."""
        h = self.history.reset_index(drop=True)
        if h.empty or "sysBP_real" not in h:
            return []
        acts = h["action"].fillna("")
        out = []
        for name in [a for a in acts.unique() if a]:
            idx = h.index[acts == name]
            start, end = idx.min(), idx.max()
            before = h.loc[max(0, start - window):start - 1, "sysBP_real"].dropna()
            after = h.loc[max(start, end - window + 1):end, "sysBP_real"].dropna()
            if len(before) >= 3 and len(after) >= 3:
                out.append({"action": name,
                            "started": h.loc[start, "date"].strftime("%Y-%m-%d"),
                            "days": int(end - start + 1),
                            "sysBP_change": round(after.mean() - before.mean(), 1)})
        return out

    def what_if_options(self):
        s = self.state()
        opts = {
            "Lower systolic BP by 10": {"sysBP": s["sysBP"] - 10, "diaBP": s["diaBP"] - 5},
            "Lower cholesterol by 30": {"totChol": s["totChol"] - 30},
            "Lower BMI by 2": {"BMI": s["BMI"] - 2},
            "Lower glucose by 10": {"glucose": s["glucose"] - 10},
        }
        if s.get("currentSmoker"):
            opts["Quit smoking"] = {"currentSmoker": 0, "cigsPerDay": 0}
        base = self.risk()
        res = [{"option": k, "risk": self.risk(o), "change": self.risk(o) - base}
               for k, o in opts.items()]
        return sorted(res, key=lambda r: r["change"])


def quick_risk(values: dict, bundle=None):
    """One-off risk prediction (not a twin - no history)."""
    b = bundle or load_model()
    s = dict(b["medians"])
    s.update({k: v for k, v in values.items() if v is not None})
    return float(b["model"].predict_proba(pd.DataFrame([s])[b["features"]])[0, 1])
