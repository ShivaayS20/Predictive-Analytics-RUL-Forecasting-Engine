import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Predictive Analytics & RUL Forecasting Engine",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

[data-testid="stAppViewContainer"] {
    background-color: #0a0f1e;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1530 0%, #0a1020 100%);
    border-right: 1px solid #1e2d4d;
}
[data-testid="stHeader"] {
    background-color: #0a0f1e;
}
[data-testid="stToolbar"] {
    display: none;
}

.main-header {
    background: linear-gradient(135deg, #0d1530 0%, #112244 50%, #0a1020 100%);
    border: 1px solid #1e3a6e;
    border-radius: 16px;
    padding: 28px 36px;
    margin-bottom: 24px;
    position: relative;
    overflow: hidden;
}
.main-header::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #0050ff, #00c8ff, #0050ff);
}
.main-title {
    font-size: 1.9rem;
    font-weight: 700;
    color: #ffffff;
    margin: 0 0 4px 0;
    letter-spacing: -0.02em;
}
.main-subtitle {
    font-size: 0.82rem;
    color: #5b7fa6;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    margin: 0;
}
.live-indicator {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(0, 200, 100, 0.1);
    border: 1px solid rgba(0, 200, 100, 0.3);
    border-radius: 99px;
    padding: 4px 12px;
    font-size: 0.72rem;
    color: #00c864;
    font-weight: 500;
}
.live-dot {
    width: 7px; height: 7px;
    background: #00c864;
    border-radius: 50%;
    animation: pulse 2s infinite;
}
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0.3; }
}

.kpi-card {
    background: linear-gradient(135deg, #0d1530, #112040);
    border: 1px solid #1e3a6e;
    border-radius: 14px;
    padding: 22px 20px;
    text-align: center;
    position: relative;
    overflow: hidden;
    height: 140px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}
.kpi-card::after {
    content: '';
    position: absolute;
    bottom: 0; left: 0; right: 0;
    height: 2px;
}
.kpi-card.green::after  { background: #00c864; }
.kpi-card.blue::after   { background: #0080ff; }
.kpi-card.red::after    { background: #ff4444; }
.kpi-card.slate::after  { background: #5b7fa6; }

.kpi-label {
    font-size: 0.68rem;
    font-weight: 600;
    color: #5b7fa6;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 8px;
}
.kpi-value {
    font-size: 2.1rem;
    font-weight: 700;
    line-height: 1;
    margin-bottom: 6px;
}
.kpi-sub {
    font-size: 0.70rem;
    color: #3d5470;
}

.section-title {
    font-size: 0.72rem;
    font-weight: 600;
    color: #5b7fa6;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    margin: 28px 0 14px 0;
    padding-bottom: 8px;
    border-bottom: 1px solid #1e2d4d;
}

.sidebar-logo {
    text-align: center;
    padding: 20px 0 16px;
    border-bottom: 1px solid #1e2d4d;
    margin-bottom: 20px;
}
.sidebar-logo-text {
    font-size: 1.15rem;
    font-weight: 700;
    color: #ffffff;
    letter-spacing: -0.01em;
}
.sidebar-logo-sub {
    font-size: 0.65rem;
    color: #5b7fa6;
    text-transform: uppercase;
    letter-spacing: 0.1em;
}

.unit-stat-card {
    background: #0d1530;
    border: 1px solid #1e2d4d;
    border-radius: 10px;
    padding: 14px 16px;
    margin-bottom: 10px;
}
.unit-stat-label {
    font-size: 0.65rem;
    font-weight: 600;
    color: #5b7fa6;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 4px;
}
.unit-stat-value {
    font-size: 1.6rem;
    font-weight: 700;
    color: #ffffff;
    line-height: 1.1;
}
.unit-stat-sub {
    font-size: 0.68rem;
    color: #3d5470;
    margin-top: 2px;
}

.status-pill {
    display: inline-block;
    padding: 5px 14px;
    border-radius: 99px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}
.pill-anomaly { background: rgba(255,68,68,0.15); color: #ff6b6b; border: 1px solid rgba(255,68,68,0.4); }
.pill-normal  { background: rgba(0,200,100,0.12); color: #00c864; border: 1px solid rgba(0,200,100,0.3); }

.footer-bar {
    margin-top: 48px;
    padding: 16px 0;
    border-top: 1px solid #1e2d4d;
    text-align: center;
    color: #2d4060;
    font-size: 0.70rem;
}

div[data-testid="stSelectbox"] label { color: #5b7fa6 !important; font-size: 0.72rem !important; }
div[data-testid="stDataFrame"]        { border: 1px solid #1e2d4d; border-radius: 10px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)


DATA_DIR = "data/outputs/"


@st.cache_resource(show_spinner=False)
def load_models():
    xgb_model  = joblib.load(os.path.join(DATA_DIR, "xgb_model.pkl"))
    iso_forest = joblib.load(os.path.join(DATA_DIR, "iso_forest.pkl"))
    scaler     = joblib.load(os.path.join(DATA_DIR, "scaler.pkl"))
    return xgb_model, iso_forest, scaler


@st.cache_data(show_spinner=False)
def load_tables():
    urgency_df  = pd.read_csv(os.path.join(DATA_DIR, "urgency_df.csv"))
    schedule_df = pd.read_csv(os.path.join(DATA_DIR, "schedule_df.csv"))
    return urgency_df, schedule_df


@st.cache_data(show_spinner=False)
def load_config():
    config_path = os.path.join(DATA_DIR, "config.json")
    if os.path.exists(config_path):
        with open(config_path) as f:
            return json.load(f)
    return {"COST_REACTIVE": 14000, "COST_PREVENTIVE": 1700}


NUMERIC_COLS_URGENCY  = ["engine_id", "predicted_rul", "risk_score",
                         "urgency_score", "anomaly_count",
                         "failure_prob", "expected_savings"]
NUMERIC_COLS_SCHEDULE = ["engine_id", "priority", "urgency_score",
                         "predicted_rul", "anomaly_count", "units_scheduled"]


def _coerce_numeric(df, cols):
    df = df.copy()
    # Drop any duplicate columns produced by rename collisions before coercing
    df = df.loc[:, ~df.columns.duplicated(keep="first")]
    for c in cols:
        if c in df.columns:
            col_data = df[c]
            # If rename created duplicate cols, df[c] returns a DataFrame — skip those
            if isinstance(col_data, pd.DataFrame):
                df[c] = col_data.iloc[:, 0]
                col_data = df[c]
            df[c] = pd.to_numeric(col_data, errors="coerce")
    for c in ["engine_id", "anomaly_count", "priority", "units_scheduled"]:
        if c in df.columns:
            df[c] = df[c].fillna(0).astype(int)
    return df


def _build_col_map_urgency(columns):
    col_map = {}
    seen_targets = set()
    for c in columns:
        cl = c.lower().replace(" ", "_")
        if   ("engine" in cl or "unit_nr" in cl) and "engine_id"       not in seen_targets: t = "engine_id"
        elif "rul"            in cl               and "predicted_rul"   not in seen_targets: t = "predicted_rul"
        elif "risk_score"     in cl               and "risk_score"      not in seen_targets: t = "risk_score"
        elif "urgency_score"  in cl               and "urgency_score"   not in seen_targets: t = "urgency_score"
        elif "urgency_level"  in cl               and "urgency_level"   not in seen_targets: t = "urgency_level"
        elif "urgency_color"  in cl               and "urgency_color"   not in seen_targets: t = "urgency_color"
        elif "anomaly"        in cl               and "anomaly_count"   not in seen_targets: t = "anomaly_count"
        elif "failure_prob"   in cl               and "failure_prob"    not in seen_targets: t = "failure_prob"
        elif "expected_sav"   in cl               and "expected_savings" not in seen_targets: t = "expected_savings"
        elif "should_act"     in cl               and "should_act"      not in seen_targets: t = "should_act"
        elif "risk"           in cl               and "risk_score"      not in seen_targets: t = "risk_score"
        else: continue
        col_map[c] = t
        seen_targets.add(t)
    return col_map


def _build_col_map_schedule(columns):
    col_map = {}
    seen_targets = set()
    for c in columns:
        cl = c.lower().replace(" ", "_")
        if   "date"           in cl               and "visit_date"      not in seen_targets: t = "visit_date"
        elif ("unit_nr" in cl or "engine" in cl)  and "engine_id"       not in seen_targets: t = "engine_id"
        elif "priority"       in cl               and "priority"        not in seen_targets: t = "priority"
        elif "urgency_level"  in cl               and "urgency_level"   not in seen_targets: t = "urgency_level"
        elif "cost"           in cl               and "cost_avoided"    not in seen_targets: t = "cost_avoided"
        elif "urgency_score"  in cl               and "urgency_score"   not in seen_targets: t = "urgency_score"
        elif "rul"            in cl               and "predicted_rul"   not in seen_targets: t = "predicted_rul"
        elif "anomaly"        in cl               and "anomaly_count"   not in seen_targets: t = "anomaly_count"
        elif "scheduled"      in cl               and "units_scheduled" not in seen_targets: t = "units_scheduled"
        else: continue
        col_map[c] = t
        seen_targets.add(t)
    return col_map


def normalise_urgency(df):
    col_map = _build_col_map_urgency(df.columns.tolist())
    df = df.rename(columns=col_map)
    df = _coerce_numeric(df, NUMERIC_COLS_URGENCY)
    return df


def normalise_schedule(df):
    col_map = _build_col_map_schedule(df.columns.tolist())
    df = df.rename(columns=col_map)
    df = _coerce_numeric(df, NUMERIC_COLS_SCHEDULE)
    return df


def compute_kpis(urgency_df, config):
    """
    Savings  = sum over engines where expected proactive cost < expected reactive cost
    ROI      = total_savings / total_preventive_spend × 100
    Critical = count of units with risk_score > 80
    """
    FAILURE_PROB = {"CRITICAL": 1.0, "HIGH": 0.6, "MEDIUM": 0.2, "LOW": 0.05}
    cost_r = config.get("COST_REACTIVE",   14000)
    cost_p = config.get("COST_PREVENTIVE",  1700)

    df = urgency_df.copy()
    df["risk_score"] = pd.to_numeric(df["risk_score"], errors="coerce").fillna(0).astype(float)

    if "failure_prob" not in df.columns:
        if "risk_level" in df.columns:
            df["failure_prob"] = df["risk_level"].str.upper().map(FAILURE_PROB).fillna(0.05)
        elif "urgency_level" in df.columns:
            df["failure_prob"] = df["urgency_level"].str.upper().map(FAILURE_PROB).fillna(0.05)
        else:
            df["failure_prob"] = (df["risk_score"] / 100).clip(0.05, 1.0)

    if "expected_savings" not in df.columns:
        df["exp_reactive"]  = df["failure_prob"] * cost_r
        df["exp_preventive"]= cost_p
        df["expected_savings"] = df["exp_reactive"] - df["exp_preventive"]

    if "should_act" not in df.columns:
        df["should_act"] = df["expected_savings"] > 0

    total_savings    = df.loc[df["should_act"], "expected_savings"].sum()
    total_preventive = df.loc[df["should_act"], "exp_preventive" if "exp_preventive" in df.columns else "expected_savings"].sum()
    roi              = (total_savings / cost_p / df["should_act"].sum() * 100) if df["should_act"].sum() > 0 else 0

    total_preventive = cost_p * int(df["should_act"].sum())
    roi              = (total_savings / total_preventive * 100) if total_preventive > 0 else 0
    critical_count   = int((df["risk_score"] > 80).sum())

    return total_savings, roi, critical_count


def risk_tier(score):
    if score > 80:  return "Critical", "#ff4444"
    if score > 60:  return "High",     "#ffaa00"
    if score > 40:  return "Medium",   "#4488ff"
    return               "Healthy",  "#00c864"


def is_anomaly_unit(unit_row):
    try:
        urgency = float(unit_row.get("urgency_score", unit_row.get("risk_score", 0)) or 0)
    except (TypeError, ValueError):
        urgency = 0.0
    return urgency >= 70


def render_priority_queue(urgency_df):
    display_cols_priority = [
        ("engine_id",    "Unit ID"),
        ("predicted_rul","RUL (cycles)"),
        ("risk_score",   "Risk Score"),
        ("urgency_score","Urgency Score"),
        ("urgency_level","Level"),
        ("anomaly_count","Anomalies"),
    ]
    available = [(src, dst) for src, dst in display_cols_priority if src in urgency_df.columns]
    src_cols  = [s for s, _ in available]
    dst_cols  = [d for _, d in available]

    table = urgency_df[src_cols].copy().sort_values("risk_score", ascending=False)
    table.columns = dst_cols

    def colour_rows(row):
        score = float(row.get("Risk Score", 0) or 0)
        if score > 80:  bg = "#2a0d0d"; fg = "#ff6b6b"
        elif score > 60: bg = "#251a04"; fg = "#ffcc66"
        elif score > 40: bg = "#0d1a2a"; fg = "#6699ff"
        else:            bg = "#0a1a12"; fg = "#44dd88"
        return [f"background-color:{bg}; color:{fg}"] * len(row)

    fmt = {}
    if "RUL (cycles)"   in table.columns: fmt["RUL (cycles)"]   = "{:.1f}"
    if "Risk Score"     in table.columns: fmt["Risk Score"]     = "{:.1f}"
    if "Urgency Score"  in table.columns: fmt["Urgency Score"]  = "{:.1f}"

    styled = table.style.apply(colour_rows, axis=1).format(fmt)
    st.dataframe(styled, use_container_width=True, height=340)


def render_outlook_chart(schedule_df):
    """
    Bar chart of technician dispatches per day for the next 7 days.
    Groups schedule_df by visit_date and counts units per day.
    """
    df = schedule_df.copy()

    if "visit_date" in df.columns:
        df["visit_date"] = pd.to_datetime(df["visit_date"], errors="coerce")
        today  = pd.Timestamp.today().normalize()
        window = df[(df["visit_date"] >= today) &
                    (df["visit_date"] <= today + timedelta(days=7))].copy()

        if window.empty:
            window = df.copy()
            window["visit_date"] = pd.to_datetime(window["visit_date"], errors="coerce")

        daily = window.groupby("visit_date").size().reset_index(name="dispatches")
        daily["date_label"] = daily["visit_date"].dt.strftime("%a %b %d")

        PRIORITY_COLOR = {1: "#ff4444", 2: "#ffaa00", 3: "#4488ff", 4: "#00c864"}
        if "priority" in window.columns:
            breakdown = (window.groupby(["visit_date", "priority"])
                               .size().reset_index(name="count"))
            fig = go.Figure()
            for p in sorted(breakdown["priority"].unique()):
                sub   = breakdown[breakdown["priority"] == p]
                sub   = sub.merge(daily[["visit_date","date_label"]], on="visit_date")
                color = PRIORITY_COLOR.get(int(p), "#5b7fa6")
                names = {1:"Immediate", 2:"This Week", 3:"This Month", 4:"Routine"}
                fig.add_trace(go.Bar(
                    x=sub["date_label"], y=sub["count"],
                    name=names.get(int(p), f"P{p}"),
                    marker_color=color,
                    text=sub["count"], textposition="inside",
                    textfont=dict(color="#0a0f1e", size=11)
                ))
            fig.update_layout(barmode="stack")
        else:
            fig = go.Figure(go.Bar(
                x=daily["date_label"], y=daily["dispatches"],
                marker_color="#0080ff",
                text=daily["dispatches"], textposition="outside",
                textfont=dict(color="#5b7fa6", size=11)
            ))
    elif "units_scheduled" in df.columns:
        df["date_label"] = df.get("visit_date", pd.Series(range(len(df)))).astype(str)
        fig = go.Figure(go.Bar(
            x=df["date_label"], y=df["units_scheduled"],
            marker_color="#0080ff",
            text=df["units_scheduled"], textposition="outside",
            textfont=dict(color="#5b7fa6", size=11)
        ))
    else:
        st.info("Schedule data format not recognised.")
        return

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#5b7fa6", family="Inter"),
        margin=dict(l=8, r=8, t=8, b=8),
        xaxis=dict(showgrid=False, tickcolor="#1e2d4d", linecolor="#1e2d4d"),
        yaxis=dict(showgrid=True,  gridcolor="#1e2d4d", tickcolor="#1e2d4d",
                   title="Units Dispatched"),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#1e2d4d",
                    orientation="h", yanchor="bottom", y=1.02),
        height=320,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def render_fleet_scatter(urgency_df):
    if "predicted_rul" not in urgency_df.columns or "anomaly_count" not in urgency_df.columns:
        st.info("Fleet scatter requires predicted_rul and anomaly_count columns.")
        return

    df = urgency_df.copy()
    fig = px.scatter(
        df,
        x="predicted_rul", y="anomaly_count",
        color="risk_score",
        color_continuous_scale=[[0,"#00c864"],[0.4,"#ffaa00"],[0.8,"#ff4444"],[1,"#cc0000"]],
        range_color=[0, 100],
        hover_data={c: True for c in ["engine_id","urgency_level","urgency_score"]
                    if c in df.columns},
        size_max=16,
    )
    fig.add_vline(x=30, line_dash="dash", line_color="#ff4444",
                  annotation_text="RUL=30", annotation_font_color="#ff4444",
                  annotation_font_size=10)
    fig.add_vline(x=60, line_dash="dash", line_color="#ffaa00",
                  annotation_text="RUL=60", annotation_font_color="#ffaa00",
                  annotation_font_size=10)

    if "engine_id" in df.columns:
        for _, row in df.nsmallest(5, "predicted_rul").iterrows():
            fig.add_annotation(
                x=row["predicted_rul"], y=row["anomaly_count"],
                text=f"E{int(row['engine_id'])}", showarrow=False,
                yshift=12, font=dict(size=9, color="#c0cfe0")
            )

    fig.update_traces(marker=dict(size=11, line=dict(width=1, color="#0a0f1e")))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#5b7fa6", family="Inter"),
        coloraxis_colorbar=dict(bgcolor="rgba(0,0,0,0)", tickcolor="#1e2d4d",
                                title="Risk Score"),
        margin=dict(l=8, r=8, t=8, b=8),
        xaxis=dict(showgrid=True, gridcolor="#1e2d4d",
                   title="Predicted RUL (cycles)"),
        yaxis=dict(showgrid=True, gridcolor="#1e2d4d",
                   title="Anomaly Count"),
        height=340,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


# ─────────────────────────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────

try:
    xgb_model, iso_forest, scaler = load_models()
    urgency_raw, schedule_raw     = load_tables()
    config                        = load_config()
except FileNotFoundError as exc:
    st.error(f"""
    **Missing artefact:** `{exc}`

    Ensure all six output files from `TowerGuard_Production.ipynb` are placed in `data/outputs/`:
    - `xgb_model.pkl`  · `iso_forest.pkl`  · `scaler.pkl`
    - `urgency_df.csv` · `schedule_df.csv` · `config.json`
    """)
    st.stop()

urgency_df  = normalise_urgency(urgency_raw)
schedule_df = normalise_schedule(schedule_raw)

total_savings, roi, critical_count = compute_kpis(urgency_df, config)
total_units  = len(urgency_df)
urgency_df["risk_score"] = pd.to_numeric(urgency_df["risk_score"], errors="coerce").fillna(0)
urgency_df["predicted_rul"] = pd.to_numeric(urgency_df["predicted_rul"], errors="coerce").fillna(0)
urgency_df["urgency_score"] = pd.to_numeric(urgency_df.get("urgency_score", urgency_df["risk_score"]), errors="coerce").fillna(0)
urgency_df["anomaly_count"] = pd.to_numeric(urgency_df.get("anomaly_count", 0), errors="coerce").fillna(0).astype(int)
urgency_df["engine_id"] = pd.to_numeric(urgency_df["engine_id"], errors="coerce").fillna(0).astype(int)
healthy_pct  = int((urgency_df["risk_score"] < 50).sum() / total_units * 100)


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div class='sidebar-logo'>
      <div style='font-size:2rem; margin-bottom:6px;'>📈</div>
      <div class='sidebar-logo-text'>Predictive Analytics & RUL Forecasting Engine</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='section-title' style='margin-top:0;'>Asset Diagnostics</div>",
                unsafe_allow_html=True)

    unit_ids      = sorted(urgency_df["engine_id"].astype(int).unique())
    selected_unit = st.selectbox(
        "Select Unit ID",
        unit_ids,
        format_func=lambda x: f"Engine {x:03d}"
    )

    unit_row     = urgency_df[urgency_df["engine_id"] == selected_unit].iloc[0]
    pred_rul     = float(unit_row["predicted_rul"])
    risk_score   = float(unit_row["risk_score"])
    urgency_score = float(unit_row.get("urgency_score", risk_score))
    anomaly_count = int(unit_row.get("anomaly_count", 0))
    tier, color   = risk_tier(risk_score)
    anomaly_flag  = is_anomaly_unit(unit_row)
    pill_class    = "pill-anomaly" if anomaly_flag else "pill-normal"
    pill_text     = "⚠ Anomaly Detected" if anomaly_flag else "✓ Normal Operation"

    st.markdown(f"""
    <div class='unit-stat-card'>
      <div class='unit-stat-label'>Operational Status</div>
      <span class='status-pill {pill_class}'>{pill_text}</span>
    </div>

    <div class='unit-stat-card'>
      <div class='unit-stat-label'>Predicted RUL</div>
      <div class='unit-stat-value' style='color:{color};'>{pred_rul:.0f}</div>
      <div class='unit-stat-sub'>cycles remaining before maintenance</div>
    </div>

    <div class='unit-stat-card'>
      <div class='unit-stat-label'>Risk Score</div>
      <div class='unit-stat-value' style='color:{color};'>{risk_score:.1f}<span style='font-size:1rem; color:#3d5470;'> / 100</span></div>
      <div class='unit-stat-sub'>tier: {tier}</div>
    </div>

    <div class='unit-stat-card'>
      <div class='unit-stat-label'>Urgency Score</div>
      <div class='unit-stat-value'>{urgency_score:.1f}</div>
      <div class='unit-stat-sub'>RUL ×0.7 + Anomaly density ×0.3</div>
    </div>

    <div class='unit-stat-card'>
      <div class='unit-stat-label'>Isolation Forest Flags</div>
      <div class='unit-stat-value'>{anomaly_count}</div>
      <div class='unit-stat-sub'>anomaly detections this engine</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='section-title'>Risk Gauge</div>", unsafe_allow_html=True)

    gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk_score,
        number={"font": {"color": color, "size": 32, "family": "Inter"},
                "suffix": "%"},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#1e2d4d",
                     "tickfont": {"color": "#3d5470", "size": 9}},
            "bar":  {"color": color, "thickness": 0.22},
            "bgcolor": "rgba(0,0,0,0)",
            "bordercolor": "#1e2d4d",
            "steps": [
                {"range": [0, 40],  "color": "rgba(0,200,100,0.08)"},
                {"range": [40, 60], "color": "rgba(68,136,255,0.08)"},
                {"range": [60, 80], "color": "rgba(255,170,0,0.10)"},
                {"range": [80, 100],"color": "rgba(255,68,68,0.12)"},
            ],
            "threshold": {
                "line": {"color": "#ff4444", "width": 2},
                "thickness": 0.8, "value": 80
            }
        }
    ))
    gauge.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#5b7fa6", family="Inter"),
        margin=dict(l=12, r=12, t=12, b=0),
        height=200
    )
    st.plotly_chart(gauge, use_container_width=True, config={"displayModeBar": False})


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PANEL — Header
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(f"""
<div class='main-header'>
  <div style='display:flex; justify-content:space-between; align-items:flex-start;'>
    <div>
      <div class='main-title'>📈 Predictive Analytics & RUL Forecasting Engine</div>
    </div>
    <div>
      <div class='live-indicator'>
        <div class='live-dot'></div>
        Live &nbsp;·&nbsp; {datetime.now().strftime("%d %b %Y  %H:%M")}
      </div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# KPI CARDS
# ─────────────────────────────────────────────────────────────────────────────

k1, k2, k3, k4 = st.columns(4)

with k1:
    st.markdown(f"""
    <div class='kpi-card green'>
      <div class='kpi-label'>Preventable Cost Saved</div>
      <div class='kpi-value' style='color:#00c864;'>${total_savings/1000:.0f}K</div>
      <div class='kpi-sub'>vs full reactive maintenance</div>
    </div>""", unsafe_allow_html=True)

with k2:
    st.markdown(f"""
    <div class='kpi-card blue'>
      <div class='kpi-label'>System ROI</div>
      <div class='kpi-value' style='color:#4488ff;'>{roi:.0f}%</div>
      <div class='kpi-sub'>savings ÷ preventive spend</div>
    </div>""", unsafe_allow_html=True)

with k3:
    st.markdown(f"""
    <div class='kpi-card red'>
      <div class='kpi-label'>Critical Alerts</div>
      <div class='kpi-value' style='color:#ff4444;'>{critical_count}</div>
      <div class='kpi-sub'>units with risk score &gt; 80</div>
    </div>""", unsafe_allow_html=True)

with k4:
    st.markdown(f"""
    <div class='kpi-card slate'>
      <div class='kpi-label'>Fleet Health</div>
      <div class='kpi-value' style='color:#c0cfe0;'>{healthy_pct}%</div>
      <div class='kpi-sub'>{int(healthy_pct*total_units/100)} of {total_units} units risk &lt; 50</div>
    </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# PRIORITY QUEUE
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("<div class='section-title'>Maintenance Priority Queue</div>",
            unsafe_allow_html=True)

search_col, filter_col, _ = st.columns([2, 2, 4])
with search_col:
    search_q = st.text_input("", placeholder="🔍  Search unit ID…",
                              label_visibility="collapsed")
with filter_col:
    tier_filter = st.selectbox("", ["All Tiers","Critical (>80)","High (60-80)",
                                    "Medium (40-60)","Healthy (<40)"],
                               label_visibility="collapsed")

filtered_df = urgency_df.copy()
filtered_df["risk_score"] = pd.to_numeric(filtered_df["risk_score"], errors="coerce").fillna(0)
if search_q:
    mask = filtered_df["engine_id"].astype(str).str.contains(search_q, case=False)
    filtered_df = filtered_df[mask]
if tier_filter == "Critical (>80)":
    filtered_df = filtered_df[filtered_df["risk_score"].astype(float) > 80]
elif tier_filter == "High (60-80)":
    filtered_df = filtered_df[(filtered_df["risk_score"].astype(float) > 60) & (filtered_df["risk_score"].astype(float) <= 80)]
elif tier_filter == "Medium (40-60)":
    filtered_df = filtered_df[(filtered_df["risk_score"].astype(float) > 40) & (filtered_df["risk_score"].astype(float) <= 60)]
elif tier_filter == "Healthy (<40)":
    filtered_df = filtered_df[filtered_df["risk_score"].astype(float) <= 40]

render_priority_queue(filtered_df)


# ─────────────────────────────────────────────────────────────────────────────
# FLEET LANDSCAPE + OUTLOOK
# ─────────────────────────────────────────────────────────────────────────────

col_l, col_r = st.columns([3, 2])

with col_l:
    st.markdown("<div class='section-title'>Fleet Risk Landscape</div>",
                unsafe_allow_html=True)
    st.caption("RUL vs Anomaly Density — top-left quadrant = highest urgency")
    render_fleet_scatter(urgency_df)

with col_r:
    st.markdown("<div class='section-title'>Infrastructure Outlook — Next 7 Days</div>",
                unsafe_allow_html=True)
    st.caption("Technician dispatch schedule by priority tier")
    render_outlook_chart(schedule_df)


# ─────────────────────────────────────────────────────────────────────────────
# FULL SCHEDULE TABLE
# ─────────────────────────────────────────────────────────────────────────────

with st.expander("📋  Full Maintenance Schedule", expanded=False):
    sched_display = schedule_df.copy()
    if "priority" in sched_display.columns:
        PLABEL = {1:"🔴 Immediate", 2:"🟡 This Week", 3:"🔵 This Month", 4:"🟢 Routine"}
        sched_display["priority"] = sched_display["priority"].map(PLABEL)
    sched_display.columns = [c.replace("_"," ").title() for c in sched_display.columns]
    st.dataframe(sched_display, use_container_width=True, height=320)


# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(f"""
<div class='footer-bar'>
  TowerGuard &nbsp;·&nbsp; XGBoost RUL Model (RMSE 18.73 · R² 0.796)
  &nbsp;·&nbsp; Isolation Forest Anomaly Detection (contamination = 5%)
  &nbsp;·&nbsp; NASA CMAPSS Telemetry &nbsp;·&nbsp;
  Built for Ericsson Network Infrastructure
  &nbsp;&nbsp;|&nbsp;&nbsp;
  Generated {datetime.now().strftime("%d %b %Y")}
</div>
""", unsafe_allow_html=True)