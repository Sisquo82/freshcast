"""
Fresh Forecast: a guided, foolproof time series app for fresh-produce demand.

This is the entry point. Right now it covers Step 1 of the journey:
  load data (sample or your own CSV)  ->  health check  ->  preview.
The EDA, analysis, and forecasting steps plug in from here.

Run locally:   streamlit run app.py
"""

import glob
import os

import pandas as pd
import plotly.express as px
import streamlit as st

from freshcast.ingest import load_and_validate, summarize

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "data", "samples")

# What each crafted sample is built to teach. Shown in-app so users learn by doing.
SAMPLE_GUIDE = {
    "strawberries_clean": "Textbook trend + yearly season. Best for meeting "
                          "decomposition and a first honest forecast.",
    "bananas_weekly_pattern": "Strong weekday vs weekend pattern. Watch the ACF "
                              "spike at lag 7.",
    "avocados_promo": "Promo spikes with a promo flag and price. Shows why "
                      "outside factors belong in the model.",
    "blueberries_dirty": "Gaps, duplicates, outliers, negatives, blanks. Built "
                         "to exercise the health check and cleaning.",
    "dragonfruit_intermittent": "Mostly zeros with lumpy orders. Shows why "
                                "standard models and MAPE struggle here.",
    "oranges_structural_break": "A permanent level jump mid-history. Shows why "
                                "you cannot just extend the old average.",
    "mangoes_multiplicative": "Seasonal swing grows with the level. Shows the "
                              "additive vs multiplicative choice and log transforms.",
    "lemons_stationary": "Flat, mean-reverting noise. The stationary contrast "
                         "to strawberries.",
}

STATUS_ICON = {"pass": "✅", "warn": "⚠️", "fail": "⛔"}

st.set_page_config(page_title="Fresh Forecast", page_icon="🍓", layout="wide")
st.title("🍓 Fresh Forecast")
st.caption("A hand-in-hand guide from raw data to a demand forecast, for fresh "
           "produce. No stats degree required.")

# --- data source ---------------------------------------------------------
with st.sidebar:
    st.header("1. Load your data")
    mode = st.radio("Where should the data come from?",
                    ["Use a sample", "Upload my CSV"])
    source, label = None, None

    if mode == "Use a sample":
        samples = sorted(
            os.path.splitext(os.path.basename(p))[0]
            for p in glob.glob(os.path.join(SAMPLE_DIR, "*.csv"))
        )
        pick = st.selectbox("Pick a demo series", samples)
        if pick:
            source = os.path.join(SAMPLE_DIR, f"{pick}.csv")
            label = pick
            st.info(SAMPLE_GUIDE.get(pick, ""))
    else:
        up = st.file_uploader("Your CSV needs a date column and a quantity "
                              "column.", type=["csv"])
        if up is not None:
            source, label = up, up.name

if source is None:
    st.info("Pick a sample or upload a CSV in the left panel to begin.")
    st.stop()

# --- validate ------------------------------------------------------------
df, report = load_and_validate(source)

banner = {"pass": st.success, "warn": st.warning, "fail": st.error}[report.worst]
banner(summarize(report))

left, right = st.columns([1, 1])

with left:
    st.subheader("Data health check")
    st.dataframe(
        pd.DataFrame([
            {"": STATUS_ICON[c.status], "Check": c.name, "Finding": c.message}
            for c in report.checks
        ]),
        hide_index=True,
        use_container_width=True,
    )

with right:
    st.subheader("Preview")
    if df is not None and len(df):
        fig = px.line(df, x="date", y="value",
                      title=f"{label}  (detected: {report.inferred_freq or 'unknown'})")
        fig.update_layout(margin=dict(l=0, r=0, t=40, b=0), height=340)
        st.plotly_chart(fig, use_container_width=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Points", report.n_rows)
        c2.metric("Start", str(df["date"].min().date()))
        c3.metric("End", str(df["date"].max().date()))
    else:
        st.write("No previewable series yet. Resolve the failing check above.")

st.divider()
st.caption("Next steps coming online: guided EDA, stationarity and seasonality "
           "checks, then forecasting with models matched to your data's shape.")
