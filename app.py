"""
STEP 2 - The Heart Digital Twin dashboard.

    streamlit run app.py

Educational project - not a medical device and not medical advice.
"""
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

import database as db
from body_diagram import body_html
from twin_engine import HeartTwin, MODEL_PATH, load_model, quick_risk

st.set_page_config(page_title="Heart Digital Twin", page_icon="🫀", layout="wide")

CYAN, BLUE, PINK, GREEN, AMBER = "#3ee6ff", "#2f7bff", "#ff4f8b", "#3dffa8", "#ffc14d"

st.markdown(f"""
<style>
.stApp {{ background: radial-gradient(circle at 20% 0%, #0b2a6b 0%, #050d2b 55%, #030818 100%); }}
h1, h2, h3 {{ color: {CYAN} !important; letter-spacing: 1px; }}
.card {{ background: rgba(20,60,140,.25); border: 1px solid rgba(62,230,255,.35);
        border-radius: 14px; padding: 14px 18px; box-shadow: 0 0 18px rgba(62,230,255,.15); }}
.card .label {{ color: #9fc7ff; font-size: .8rem; text-transform: uppercase; letter-spacing: 1px; }}
.card .value {{ color: white; font-size: 1.9rem; font-weight: 700; }}
.card .sub {{ color: #9fc7ff; font-size: .8rem; }}
.heart {{ font-size: 70px; text-align:center; filter: drop-shadow(0 0 18px {PINK});
         animation: beat 1s infinite; }}
@keyframes beat {{ 0%,100% {{transform:scale(1)}} 15% {{transform:scale(1.15)}} 30% {{transform:scale(1)}} }}
</style>""", unsafe_allow_html=True)


def card(label, value, sub="", color="white"):
    st.markdown(f"<div class='card'><div class='label'>{label}</div>"
                f"<div class='value' style='color:{color}'>{value}</div>"
                f"<div class='sub'>{sub}</div></div>", unsafe_allow_html=True)


def style(fig, h=320):
    fig.update_layout(template="plotly_dark", height=h, margin=dict(l=10, r=10, t=40, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(10,30,80,.35)",
                      legend=dict(orientation="h", y=-0.15))
    return fig


def risk_color(r):
    cut = bundle.get("selection_threshold", 0.20)      # 0.20 -> same bands as before
    return GREEN if r < cut / 2 else AMBER if r < cut else PINK


def bp_alert(sys_bp, dia_bp):
    if sys_bp and dia_bp and (sys_bp >= 180 or dia_bp >= 120):
        st.error("⚠️ Reading ≥ 180/120 mmHg. Re-check after 5 minutes of rest. If it stays "
                 "this high, or you have chest pain, shortness of breath, weakness or vision "
                 "problems, get emergency medical help.")


@st.cache_resource
def get_bundle(model_version):
    # A changed model file gets a new cache entry after training.
    return load_model()


# ------------------------------------------------------------------ setup
try:
    model_version = MODEL_PATH.stat().st_mtime_ns if MODEL_PATH.exists() else None
    bundle = get_bundle(model_version)
except FileNotFoundError as e:
    st.title("🫀 Heart Digital Twin")
    st.error(str(e))
    st.stop()

problem = db.check_connection()
if problem:
    st.title("🫀 Heart Digital Twin")
    st.error("Can't connect to the database (" + db.db_name() + ").")
    st.markdown(problem)
    st.info("Fix the settings in **config.py**, save it, then restart the app "
            "(Ctrl+C in the terminal, then `streamlit run app.py`).")
    st.stop()

profile = db.get_profile()
readings = db.get_readings()

st.sidebar.markdown("<div class='heart'>🫀</div>", unsafe_allow_html=True)
st.sidebar.title("Heart Digital Twin")
page = st.sidebar.radio("Go to", ["My Twin", "Dataset Twins", "Daily Reading", "Risk Predictor",
                                  "My Profile", "My Data", "Model Info"])
st.sidebar.caption(f"{len(readings)} days in your database")
st.sidebar.caption(f"Database: {db.label()}")
st.sidebar.caption("Educational project – not medical advice.")


# ------------------------------------------------------------------ pages
def page_profile():
    st.title("👤 My Profile")
    st.write("Fixed facts about you. The twin uses these with your daily readings.")
    p = profile or {}
    with st.form("profile"):
        name = st.text_input("Name", p.get("name") or "")
        c1, c2 = st.columns(2)
        sex = c1.selectbox("Sex", ["Female", "Male"], index=int(p.get("male") or 0))
        by = c2.number_input("Birth year", 1920, date.today().year - 18,
                             int(p.get("birth_year") or 1975))
        smoker = c1.checkbox("I currently smoke", bool(p.get("currentSmoker")))
        cigs = c2.number_input("Cigarettes per day", 0, 80, int(p.get("cigsPerDay") or 0))
        bpmeds = c1.checkbox("I take blood pressure medicine", bool(p.get("BPMeds")))
        hyp = c2.checkbox("I have been told I have high blood pressure", bool(p.get("prevalentHyp")))
        dia = c1.checkbox("I have diabetes", bool(p.get("diabetes")))
        stroke = c2.checkbox("I have had a stroke", bool(p.get("prevalentStroke")))
        if st.form_submit_button("Save profile", type="primary"):
            db.save_profile({"name": name, "male": int(sex == "Male"), "birth_year": int(by),
                             "currentSmoker": int(smoker), "cigsPerDay": cigs if smoker else 0,
                             "BPMeds": int(bpmeds), "prevalentStroke": int(stroke),
                             "prevalentHyp": int(hyp), "diabetes": int(dia)})
            st.success("Profile saved.")
            st.rerun()


def page_reading():
    st.title("➕ Daily Reading")
    st.write("Add today's measurements. Each new reading **syncs** the twin: it first "
             "predicts your value, then corrects itself with the real one.")
    with st.form("reading", clear_on_submit=True):
        d = st.date_input("Date", date.today())
        c1, c2, c3 = st.columns(3)
        sys_bp = c1.number_input("Systolic BP (top)", 70, 250, 120)
        dia_bp = c2.number_input("Diastolic BP (bottom)", 40, 150, 80)
        hr = c3.number_input("Resting heart rate", 30, 200, 70)
        st.markdown("**Optional – only if measured today**")
        c4, c5, c6, c7 = st.columns(4)
        bmi = c4.number_input("BMI", 0.0, 70.0, 0.0, 0.1, help="Leave 0 if not measured")
        chol = c5.number_input("Total cholesterol (mg/dL)", 0, 600, 0)
        glu = c6.number_input("Glucose (mg/dL)", 0, 500, 0)
        cigs = c7.number_input("Cigarettes today", -1, 80, -1, help="-1 = not recorded")
        action = st.text_input("Action I'm doing (e.g. low_salt, walking, new_medicine)",
                               value=(readings["action"].dropna().iloc[-1]
                                      if len(readings) and readings["action"].notna().any() else ""))
        note = st.text_input("Note")
        if st.form_submit_button("Save reading & sync twin", type="primary"):
            db.add_reading({"date": d.isoformat(), "sysBP": sys_bp, "diaBP": dia_bp,
                            "heartRate": hr, "BMI": bmi or None, "totChol": chol or None,
                            "glucose": glu or None, "cigsPerDay": None if cigs < 0 else cigs,
                            "action": action.strip() or None, "note": note or None})
            st.session_state["saved"] = (sys_bp, dia_bp)
            st.rerun()
    if "saved" in st.session_state:
        s, dd = st.session_state.pop("saved")
        st.success(f"Saved {s:.0f}/{dd:.0f}. Open **My Twin** to see the update.")
        bp_alert(s, dd)
    st.caption("Tip: measure at the same time each day, seated, after 5 minutes of rest. "
               "Keep the same action name every day while you're doing it.")


def page_predictor():
    st.title("🧮 Risk Predictor")
    st.write("One-off 10-year heart disease risk from values you type in. "
             "This is the **prediction model alone**. It has no memory, so it's not the twin.")
    p = profile or {}
    c1, c2, c3 = st.columns(3)
    vals = {
        "male": int(c1.selectbox("Sex", ["Female", "Male"], index=int(p.get("male") or 0)) == "Male"),
        "age": c2.slider("Age", 30, 80, 50),
        "sysBP": c3.slider("Systolic BP", 90, 220, 130),
        "diaBP": c1.slider("Diastolic BP", 50, 140, 82),
        "totChol": c2.slider("Total cholesterol", 120, 400, 220),
        "BMI": c3.slider("BMI", 15.0, 50.0, 26.0),
        "glucose": c1.slider("Glucose", 50, 300, 85),
        "heartRate": c2.slider("Heart rate", 40, 140, 75),
        "cigsPerDay": c3.slider("Cigarettes per day", 0, 60, 0),
    }
    vals["currentSmoker"] = int(vals["cigsPerDay"] > 0)
    c4, c5, c6, c7 = st.columns(4)
    vals["BPMeds"] = int(c4.checkbox("BP medicine"))
    vals["prevalentHyp"] = int(c5.checkbox("High BP diagnosed"))
    vals["diabetes"] = int(c6.checkbox("Diabetes"))
    vals["prevalentStroke"] = int(c7.checkbox("Past stroke"))
    r = quick_risk(vals, bundle)
    components.html(body_html(vals, r, title="RISK PREDICTOR · ONE-OFF (NOT THE TWIN)"),
                    height=750)
    st.plotly_chart(gauge(r, bundle.get("outcome_label", "10-year CHD risk")), width="stretch")


def gauge(r, title):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=r * 100, number={"suffix": "%", "valueformat": ".1f"},
        title={"text": title},
        gauge={"axis": {"range": [0, 50]}, "bar": {"color": risk_color(r)},
               "bgcolor": "rgba(10,30,80,.4)",
               "steps": [{"range": [0, 10], "color": "rgba(61,255,168,.15)"},
                         {"range": [10, 20], "color": "rgba(255,193,77,.15)"},
                         {"range": [20, 50], "color": "rgba(255,79,139,.15)"}]}))
    style(fig, 280)
    fig.update_layout(margin=dict(l=40, r=40, t=60, b=10))
    return fig


def page_twin():
    name = (profile or {}).get("name") or "you"
    st.title(f"🫀 Digital Twin of {name}")
    if not profile:
        st.info("Start by filling in **My Profile**.")
        return
    if len(readings) < 2:
        st.info("Add at least 2 daily readings in **Daily Reading** (or load demo data in "
                "**My Data**) and your twin will appear here.")
        return

    twin = HeartTwin(dict(profile), readings, bundle)
    s = twin.state()
    risk_now = twin.risk()
    _, risk_30 = twin.forecast(30)
    trend = twin.trend_per_month("sysBP")
    acc = twin.accuracy().get("sysBP", {})
    h = twin.history

    last = readings.iloc[-1]
    bp_alert(last["sysBP"], last["diaBP"])

    c = st.columns(5)
    with c[0]:
        card("Twin blood pressure", f"{s['sysBP']:.0f}/{s['diaBP']:.0f}",
             f"last real: {last['sysBP']:.0f}/{last['diaBP']:.0f}", CYAN)
    with c[1]:
        card("Resting heart rate", f"{s['heartRate']:.0f}", "bpm (twin estimate)", CYAN)
    with c[2]:
        card("BP trend", f"{trend:+.1f}", "mmHg per month",
             GREEN if trend <= 0 else AMBER)
    with c[3]:
        card("10-yr heart risk", f"{risk_now:.1%}",
             f"in 30 days if trend holds: {risk_30:.1%}", risk_color(risk_now))
    with c[4]:
        card("Twin accuracy", f"±{acc.get('avg_error', 0):.1f}",
             f"mmHg avg miss · 'same as yesterday' guess: ±{acc.get('naive', 0):.1f}",
             GREEN if acc.get('avg_error', 0) <= acc.get('naive', 0) else AMBER)

    st.write("")
    components.html(body_html(s, risk_now, measured=set(twin.filters),
                              title=f"DIGITAL TWIN · {name.upper()} · LIVE"), height=750)

    left, right = st.columns([2, 1])
    with left:
        fig = go.Figure()
        fig.add_scatter(x=h["date"], y=h["sysBP_real"], mode="markers", name="Real you",
                        marker=dict(color=BLUE, size=7, opacity=.7))
        fig.add_scatter(x=h["date"], y=h["sysBP_twin"], name="Twin (true level)",
                        line=dict(color=CYAN, width=3))
        fc = twin.forecast_series("sysBP", 30)
        fig.add_scatter(x=fc["date"], y=fc["value"], name="Twin forecast",
                        line=dict(color=AMBER, dash="dash"))
        for a in twin.action_effects():
            fig.add_vline(x=pd.Timestamp(a["started"]), line=dict(color=GREEN, dash="dot"))
            fig.add_annotation(x=pd.Timestamp(a["started"]), y=1, yref="paper",
                               text=a["action"], showarrow=False, font=dict(color=GREEN))
        lo = min(h["sysBP_real"].min(), fc["value"].min()) - 8
        hi = max(h["sysBP_real"].max(), fc["value"].max()) + 8
        fig.add_hrect(y0=lo, y1=min(120, hi), fillcolor=GREEN, opacity=.06, line_width=0)
        fig.update_layout(title="Systolic BP: real you vs your twin", yaxis_title="mmHg",
                          yaxis_range=[lo, hi])
        st.plotly_chart(style(fig, 380), width="stretch")
    with right:
        st.plotly_chart(gauge(risk_now, "Twin's 10-yr risk"), width="stretch")

    l2, r2 = st.columns(2)
    with l2:
        fig = go.Figure()
        fig.add_scatter(x=h["date"], y=h["risk_smooth"] * 100, name="Risk (7-day avg)",
                        line=dict(color=PINK, width=3), fill="tozeroy",
                        fillcolor="rgba(255,79,139,.12)")
        fig.update_layout(title="Your 10-year risk over time", yaxis_title="%")
        st.plotly_chart(style(fig), width="stretch")
    with r2:
        err = (h["sysBP_real"] - h["sysBP_pred"]).abs()
        fig = go.Figure()
        fig.add_bar(x=h["date"], y=err, name="Daily miss", marker_color=BLUE, opacity=.6)
        fig.add_scatter(x=h["date"], y=err.rolling(7, min_periods=1).mean(),
                        name="7-day avg miss", line=dict(color=CYAN, width=3))
        naive = h["sysBP_real"].diff().abs()
        fig.add_scatter(x=h["date"], y=naive.rolling(7, min_periods=1).mean(),
                        name="'Same as yesterday' guess (7-day avg)",
                        line=dict(color=AMBER, width=2, dash="dot"))
        fig.update_layout(title="Self-correction: twin's prediction error", yaxis_title="mmHg")
        st.plotly_chart(style(fig), width="stretch")

    st.subheader("🧪 What-if lab")
    st.caption("Test changes on the twin before trying them in real life.")
    w1, w2 = st.columns([1, 1])
    with w1:
        nb = st.slider("Systolic BP", 90, 200, int(s["sysBP"]))
        nc = st.slider("Cholesterol", 120, 400, int(s["totChol"]))
        nbmi = st.slider("BMI", 15.0, 50.0, float(round(s["BMI"], 1)))
        nsmoke = st.checkbox("Smoker", bool(s.get("currentSmoker")))
        over = {"sysBP": nb, "diaBP": s["diaBP"] + (nb - s["sysBP"]) / 2, "totChol": nc,
                "BMI": nbmi, "currentSmoker": int(nsmoke),
                "cigsPerDay": s.get("cigsPerDay") if nsmoke else 0}
        r_new = twin.risk(over)
        card("What-if risk", f"{r_new:.1%}", f"{(r_new - risk_now) * 100:+.1f} points vs now",
             risk_color(r_new))
    with w2:
        opts = twin.what_if_options()
        fig = go.Figure(go.Bar(y=[o["option"] for o in opts],
                               x=[o["change"] * 100 for o in opts], orientation="h",
                               marker_color=[GREEN if o["change"] < 0 else AMBER for o in opts]))
        fig.update_layout(title="Twin's suggestion ranking (risk change, points)")
        st.plotly_chart(style(fig, 300), width="stretch")

    st.subheader("🔁 Did my actions work? (measured on the real you)")
    eff = twin.action_effects()
    if eff:
        st.dataframe(pd.DataFrame(eff).rename(columns={"sysBP_change": "Systolic BP change (mmHg)"}),
                     width="stretch", hide_index=True)
        st.caption("Compares the week before the action started with its most recent week.")
    else:
        st.write("Write an action name in your daily readings (e.g. `low_salt`) and keep "
                 "logging. After about 2 weeks the twin will measure its real effect on you.")


def page_data():
    st.title("🗂 My Data (database of the real you)")
    if len(readings):
        st.dataframe(readings, width="stretch", hide_index=True)
        st.download_button("Download as CSV", readings.to_csv(index=False),
                           "my_heart_readings.csv", "text/csv")
        c1, c2 = st.columns([2, 1])
        dd = c1.selectbox("Delete a reading", readings["date"][::-1])
        if c2.button("Delete"):
            db.delete_reading(dd)
            st.rerun()
    else:
        st.write("No readings yet.")
    st.subheader("Import from CSV")
    st.caption("Columns: date, sysBP, diaBP, heartRate (optional: BMI, totChol, glucose, "
               "cigsPerDay, action, note)")
    up = st.file_uploader("CSV file", type="csv")
    if up and st.button("Import"):
        st.success(f"Imported {db.import_csv(up)} rows.")
        st.rerun()
    st.subheader("Try it with demo data")
    if st.button("Load 75 days of demo data (adds a demo profile if none)"):
        load_demo()
        st.rerun()


def load_demo():
    if not profile:
        db.save_profile({"name": "Demo", "male": 1, "birth_year": 1974, "currentSmoker": 0,
                         "cigsPerDay": 0, "BPMeds": 0, "prevalentStroke": 0,
                         "prevalentHyp": 1, "diabetes": 0})
    rng = np.random.default_rng(7)
    days = pd.date_range(end=pd.Timestamp(date.today()) - pd.Timedelta(days=1), periods=75)
    true = 142 + 0.08 * np.arange(75)
    true[40:] -= np.linspace(0, 9, 35)
    for i, d in enumerate(days):
        db.add_reading({"date": d.strftime("%Y-%m-%d"),
                        "sysBP": round(true[i] + rng.normal(0, 6)),
                        "diaBP": round(90 - (4 if i > 40 else 0) + rng.normal(0, 4)),
                        "heartRate": round(74 + rng.normal(0, 4)),
                        "BMI": 28.5 if i % 30 == 0 else None,
                        "totChol": 235 if i == 0 else None,
                        "glucose": 92 if i == 0 else None,
                        "action": "low_salt" if i >= 40 else None})


# ------------------------------------------------------------------ dataset twins
@st.cache_data(show_spinner="Loading people from the dataset...")
def load_dataset_people(source, path):
    import twin_validation as tv
    if source == "Simulated":
        return [(pid, {**prof, "name": f"Simulated {pid}"}, r, info)
                for pid, prof, r, info in tv.simulate(30, 120, 42)]
    if source == "PMData":
        return [(pid, {"name": f"PMData {pid}"}, r, None)
                for pid, _, r, _ in tv.load_pmdata(path)]
    return [(pid, {**prof, "name": f"Framingham {pid}"}, r, None)
            for pid, prof, r, _ in tv.load_framingham_long(path, 300, 42)]


def page_datasets():
    import config
    from pathlib import Path
    import twin_validation as tv
    st.title("👥 Dataset Twins")
    st.caption("Replay a person from a research dataset through the same twin engine. "
               "Read-only: nothing is saved to your database.")
    src = st.radio("Source", ["Simulated", "PMData", "Framingham teaching (longitudinal)"],
                   horizontal=True)
    path = None
    if src == "PMData":
        path = st.text_input("PMData folder", getattr(config, "PMDATA_DIR", "data/pmdata"))
        if not Path(path).exists():
            st.info("Download PMData from https://datasets.simula.no/pmdata, unzip it, and "
                    "put the folder here (or type its path). Uses each person's "
                    "fitbit/resting_heart_rate.json.")
            return
    elif src != "Simulated":
        path = st.text_input("Framingham teaching CSV",
                             getattr(config, "FRAMINGHAM_LONG_CSV", "data/frmgham2.csv"))
        if not Path(path).exists():
            st.info("Request the free Framingham teaching dataset from BioLINCC "
                    "(biolincc.nhlbi.nih.gov/teaching), then put frmgham2.csv here. "
                    "BioLINCC says teaching datasets are not for publication.")
            return
    try:
        people = load_dataset_people(src.split(" ")[0], path)
    except SystemExit as e:
        st.error(str(e))
        return
    if not people:
        st.warning("No usable people found.")
        return
    ids = [p[0] for p in people]
    if len(ids) <= 20:                                   # PMData: one button per person
        pid = st.radio(f"Person ({len(ids)} available)", ids, horizontal=True)
    else:
        pid = st.selectbox(f"Person ({len(ids)} available)", ids)
    _, prof, rd, info = people[ids.index(pid)]
    twin = HeartTwin(dict(prof), rd, bundle)
    h = twin.history
    vars_ = [v for v in ["sysBP", "diaBP", "heartRate", "BMI", "totChol", "glucose"]
             if v in twin.filters]
    v = st.selectbox("Measurement", vars_)

    c = st.columns(4)
    sc = tv.score_history(h).get(v, {})
    with c[0]:
        card("Readings", f"{h[f'{v}_real'].notna().sum()}",
             f"{h['date'].min():%Y-%m-%d} → {h['date'].max():%Y-%m-%d}", CYAN)
    with c[1]:
        card("Twin now", f"{twin.filters[v].x[0]:.1f}", v, CYAN)
    with c[2]:
        card("Twin miss", f"±{sc.get('twin_mae', 0):.1f}",
             f"'same as last' ±{sc.get('last_value_mae', 0):.1f} · "
             f"7-mean ±{sc.get('mean7_mae', 0):.1f}",
             GREEN if sc and sc["twin_mae"] <= sc["last_value_mae"] else AMBER)
    with c[3]:
        if "sysBP" in twin.filters:
            card(bundle.get("outcome_label", "10-yr risk"), f"{twin.risk():.1%}",
                 "from the twin's current state", risk_color(twin.risk()))
        else:
            card("Risk", "n/a", "no blood pressure in this dataset", AMBER)

    measured = set(twin.filters)
    components.html(body_html(twin.state(), twin.risk(), measured=measured,
                              title=f"DIGITAL TWIN · {prof['name'].upper()}"), height=750)
    if "sysBP" not in measured:
        st.caption("Values marked 'est.' are not in this dataset and use population "
                   "averages, so the risk shown on the body is an estimate only.")

    fig = go.Figure()
    if info is not None and f"{v}_true" in info["truth"]:
        fig.add_scatter(x=info["truth"]["date"], y=info["truth"][f"{v}_true"],
                        name="True value (simulated)", line=dict(color=GREEN, width=2))
    d = h.dropna(subset=[f"{v}_real"])
    fig.add_scatter(x=d["date"], y=d[f"{v}_real"], mode="markers", name="Real readings",
                    marker=dict(color=BLUE, size=7, opacity=.7))
    fig.add_scatter(x=d["date"], y=d[f"{v}_twin"], name="Twin (true level)",
                    line=dict(color=CYAN, width=3))
    fig.add_scatter(x=d["date"], y=d[f"{v}_pred"], mode="markers", name="Twin's prediction",
                    marker=dict(color=AMBER, size=5, symbol="x"))
    fc = twin.forecast_series(v, 30)
    fig.add_scatter(x=fc["date"], y=fc["value"], name="Forecast (30 days)",
                    line=dict(color=AMBER, dash="dash"))
    fig.update_layout(title=f"{prof['name']}: {v}, real vs twin")
    st.plotly_chart(style(fig, 400), width="stretch")
    if src.startswith("Framingham"):
        st.caption("Exam dates are shown from a 1956 start; exams are about 6 years apart, "
                   "so the twin (built for daily readings) has little to learn from.")
    eff = twin.action_effects()
    if eff:
        st.dataframe(pd.DataFrame(eff), width="stretch", hide_index=True)
        if info is not None:
            st.caption(f"True simulated systolic effect: {info['effect_sys']:+.1f} mmHg "
                       f"({info['action']}).")
    with st.expander("Profile used and raw readings"):
        st.json(prof)
        st.dataframe(rd, width="stretch", hide_index=True)


def page_model():
    import json
    from pathlib import Path
    st.title("ℹ️ Model Info")
    model_name = bundle.get("model_name", "Saved CHD prediction model")
    st.write(f"The twin's engine: **{model_name}**, trained on {bundle.get('training_data', 'the Framingham Heart Study')}.")
    if "selection_metric" in bundle:
        objective = bundle["selection_metric"].replace("_", " ")
        cutoff = bundle.get("selection_threshold", 0.20)
        detail = "" if objective == "auc" else f" at a {cutoff:.0%} probability cutoff"
        st.caption(f"Selected by five-fold cross-validation {objective}{detail}.")
    if bundle.get("monotonic_constraints_preserved"):
        st.caption("This model retains the project's increasing-risk constraints.")
    else:
        st.caption("This model does not enforce increasing-risk constraints. "
                   "What-if predictions describe model associations, not treatment effects.")
    mpath = Path(__file__).parent / "models" / "metrics.json"
    if mpath.exists():
        st.json(json.load(open(mpath)))
        st.caption("'always_no_accuracy' = accuracy of a useless model that always says "
                   "'no disease'. Judge the model by AUC and recall.")
    st.markdown("""
**How the twin works**
1. **Sync** – every reading you save is replayed into the twin.
2. **Self-correct** – each day the twin predicts your reading, compares it to the real one,
   and corrects itself (Kalman filter). It also learns how noisy *your* readings are.
3. **Risk** – the model turns the twin's state into 10-year heart risk.
4. **Decide** – test what-ifs, act, and the twin measures if it worked on you.
""")


{"My Twin": page_twin, "Dataset Twins": page_datasets, "Daily Reading": page_reading, "Risk Predictor": page_predictor,
 "My Profile": page_profile, "My Data": page_data, "Model Info": page_model}[page]()
