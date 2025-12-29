# app.py — IPO Forensic Analyzer (FINAL UI + LOGIC CLEAN VERSION)

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =========================
# IMPORT MODELS
# =========================
from forensic import (
    beneish_m_score,
    piotroski_f_score,
    altman_z_score,
    accrual_ratio
)

from model import build_anomaly_model, composite_score
from doc_analyzer import analyze_pdf_file


# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="IPO Forensic Analyzer",
    layout="wide"
)

# =========================
# INTRO / LANDING SECTION
# =========================
st.title("IPO Forensic Analyzer")
st.subheader("AI-driven forensic accounting & disclosure risk analysis for IPOs")

st.markdown(
    """
    **What does this tool do?**  
    This application helps retail investors and analysts evaluate IPO risk by combining  
    **financial statement forensics** and **AI-based anomaly detection** with  
    **textual analysis of DRHP disclosures**.

    📌 *Objective:* Identify hidden accounting manipulation, earnings quality issues,  
    and disclosure red flags **before investing in an IPO**.
    """
)

st.divider()

# =========================
# SIDEBAR — DATA INPUT
# =========================
st.sidebar.header("Step 1: Financial Data")

uploaded_csv = st.sidebar.file_uploader(
    "Upload IPO financials (CSV)",
    type=["csv"]
)

use_sample = st.sidebar.button("Load sample dataset")

if use_sample and uploaded_csv is None:
    uploaded_csv = "sample_ipos.csv"

if uploaded_csv is None:
    st.info("⬅️ Upload a CSV file from the sidebar to begin analysis.")
    st.stop()

# =========================
# LOAD DATA
# =========================
df = pd.read_csv(uploaded_csv)

st.subheader("Uploaded Financial Data (Preview)")
st.dataframe(df.head(20), use_container_width=True)

# =========================
# COMPANY SELECTION
# =========================
st.sidebar.header("Step 2: Select Company")

companies = df["Ticker"].unique().tolist()
selected_company = st.sidebar.selectbox(
    "Choose company",
    companies
)

company_df = (
    df[df["Ticker"] == selected_company]
    .sort_values("Year")
    .reset_index(drop=True)
)

latest_row = company_df.iloc[-1]

st.subheader(f"Company Selected: {selected_company}")
st.dataframe(company_df, use_container_width=True)

# =========================
# FORENSIC METRICS
# =========================
st.divider()
st.subheader("Forensic Accounting Indicators")

metrics = {}

try:
    metrics["Piotroski F-Score"] = piotroski_f_score(company_df)
    metrics["Beneish M-Score"] = beneish_m_score(company_df)
    metrics["Altman Z-Score"] = altman_z_score(latest_row)
    metrics["Accrual Ratio"] = accrual_ratio(latest_row)
except Exception as e:
    st.error(f"Error computing forensic metrics: {e}")
    st.stop()

cols = st.columns(len(metrics))
for col, (k, v) in zip(cols, metrics.items()):
    col.metric(k, round(v, 3))

# =========================
# AI ANOMALY DETECTION
# =========================
st.divider()
st.subheader("AI-Based Anomaly Detection")

model, scaler = build_anomaly_model(df)

features = company_df[["Revenue", "PAT", "CFO"]].fillna(0)
scaled = scaler.transform(features)
iso_scores = model.decision_function(scaled)
avg_iso = float(np.mean(iso_scores))

st.metric("Isolation Forest Score (Avg)", round(avg_iso, 4))

# =========================
# COMPOSITE IPO RISK SCORE
# =========================
numeric_score = composite_score(metrics, avg_iso)
st.session_state["numeric_score"] = numeric_score

st.divider()
st.subheader("Financial Risk Assessment")

st.metric("Composite Financial Risk Score (0–100)", round(numeric_score, 2))

if numeric_score < 35:
    st.success("Low Risk — Financials appear stable")
elif numeric_score < 65:
    st.warning("Moderate Risk — Caution advised")
else:
    st.error("High Risk — Potential manipulation detected")

# =========================
# VISUALS
# =========================
st.divider()
st.subheader("Trend Analysis")

fig, ax = plt.subplots()
ax.plot(company_df["Year"], company_df["Revenue"], marker="o", label="Revenue")
ax.plot(company_df["Year"], company_df["CFO"], marker="o", label="CFO")
ax.plot(company_df["Year"], company_df["PAT"], marker="o", label="PAT")
ax.set_title("Revenue vs Cash Flow vs Profit")
ax.legend()
st.pyplot(fig)

# ================================
# DRHP DOCUMENT ANALYSIS
# ================================
st.sidebar.header("Step 3: DRHP Analysis")

pdf_file = st.sidebar.file_uploader(
    "Upload IPO Prospectus (PDF)",
    type=["pdf"]
)

if pdf_file is not None:
    st.divider()
    st.subheader("DRHP Disclosure Risk Analysis")

    with st.spinner("Analyzing prospectus text using NLP…"):
        doc_result = analyze_pdf_file(pdf_file)

    agg = doc_result["aggregated"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transparency Risk", round(agg["transparency_score"], 1))
    c2.metric("Management Risk", round(agg["management_risk"], 1))
    c3.metric("Accounting Red Flags", round(agg["accounting_redflag"], 1))
    c4.metric("Optimistic Tone", round(agg["tone_optimism"], 1))

    st.markdown("### Key Disclosure Insights")
    st.info(doc_result["summary"])

    # =========================
    # FINAL COMBINED SCORE
    # =========================
    textual_score = agg["composite_textual"]

    final_score = 0.55 * st.session_state["numeric_score"] + 0.45 * textual_score
    final_score = min(100, final_score)

    st.divider()
    st.subheader("Final IPO Investment Signal")

    st.metric("Overall IPO Risk Score (0–100)", round(final_score, 2))

    if final_score < 35:
        st.success("✅ INVEST — Low combined financial & disclosure risk")
    elif final_score < 65:
        st.warning("⚠️ CAUTION — Mixed financial and textual signals")
    else:
        st.error("❌ AVOID — High risk from accounting and disclosures")
