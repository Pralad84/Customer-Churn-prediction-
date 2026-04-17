from __future__ import annotations

import json
import pickle
from pathlib import Path

import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model


ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "churn_ann_model.keras"
SCALER_PATH = ARTIFACTS_DIR / "scaler.pkl"
FEATURE_COLUMNS_PATH = ARTIFACTS_DIR / "feature_columns.json"

st.set_page_config(
    page_title="ChurnAI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif !important;
    background-color: #0a0a0f !important;
    color: #e2e8f0 !important;
}

.stApp {
    background: #0a0a0f;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f0f1a 0%, #12121f 100%) !important;
    border-right: 1px solid #1e1e3a !important;
}

[data-testid="stSidebar"] * {
    color: #c4c4e0 !important;
}

.sidebar-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 1rem 0 1.5rem 0;
    border-bottom: 1px solid #1e1e3a;
    margin-bottom: 1.5rem;
}

.sidebar-brand-icon {
    font-size: 2rem;
    line-height: 1;
}

.sidebar-brand-text {
    font-size: 1.4rem;
    font-weight: 700;
    background: linear-gradient(90deg, #a78bfa, #60a5fa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.sidebar-section {
    background: rgba(255,255,255,0.03);
    border: 1px solid #1e1e3a;
    border-radius: 12px;
    padding: 1rem;
    margin-bottom: 1rem;
}

.sidebar-section-title {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #6366f1 !important;
    margin-bottom: 0.8rem;
}

/* ── Inputs ── */
[data-testid="stSelectbox"] > div > div,
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input {
    background: #0f0f1a !important;
    border: 1px solid #2d2d5e !important;
    border-radius: 8px !important;
    color: #e2e8f0 !important;
}

[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
    background: #6366f1 !important;
}

/* ── Button ── */
.stButton > button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.7rem 1.5rem !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    letter-spacing: 0.5px !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 0 20px rgba(99, 102, 241, 0.3) !important;
}

.stButton > button:hover {
    box-shadow: 0 0 30px rgba(99, 102, 241, 0.6) !important;
    transform: translateY(-2px) !important;
}

/* ── Top bar ── */
.topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 1.2rem 2rem;
    background: rgba(255,255,255,0.02);
    border: 1px solid #1e1e3a;
    border-radius: 16px;
    margin-bottom: 2rem;
}

.topbar-title {
    font-size: 1.6rem;
    font-weight: 700;
    background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.topbar-badge {
    background: rgba(99,102,241,0.15);
    border: 1px solid #6366f1;
    color: #a5b4fc !important;
    padding: 0.3rem 0.9rem;
    border-radius: 20px;
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 1px;
}

/* ── Welcome card ── */
.welcome-card {
    background: linear-gradient(135deg, rgba(99,102,241,0.08), rgba(139,92,246,0.05));
    border: 1px solid #2d2d5e;
    border-radius: 20px;
    padding: 4rem 3rem;
    text-align: center;
    margin-top: 1rem;
}

.welcome-card h2 {
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(90deg, #a78bfa, #60a5fa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 1rem;
}

.welcome-card p {
    color: #94a3b8;
    font-size: 1.05rem;
    max-width: 560px;
    margin: 0 auto;
    line-height: 1.7;
}

.step-grid {
    display: flex;
    gap: 1rem;
    justify-content: center;
    margin-top: 2.5rem;
    flex-wrap: wrap;
}

.step-item {
    background: rgba(255,255,255,0.03);
    border: 1px solid #1e1e3a;
    border-radius: 12px;
    padding: 1rem 1.5rem;
    min-width: 140px;
    text-align: center;
}

.step-num {
    font-size: 1.5rem;
    font-weight: 700;
    color: #6366f1;
}

.step-label {
    font-size: 0.8rem;
    color: #64748b;
    margin-top: 0.3rem;
}

/* ── Result cards ── */
.result-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 1rem;
    margin: 1.5rem 0;
}

.result-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid #1e1e3a;
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
    position: relative;
    overflow: hidden;
}

.result-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    border-radius: 16px 16px 0 0;
}

.result-card.danger::before { background: linear-gradient(90deg, #ef4444, #f97316); }
.result-card.safe::before   { background: linear-gradient(90deg, #10b981, #34d399); }
.result-card.info::before   { background: linear-gradient(90deg, #6366f1, #8b5cf6); }

.result-label {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #64748b;
    margin-bottom: 0.8rem;
}

.result-value {
    font-size: 2.5rem;
    font-weight: 700;
}

.result-value.danger { color: #f87171; }
.result-value.safe   { color: #34d399; }
.result-value.info   { color: #a78bfa; font-size: 1.6rem; margin-top: 0.4rem; }

.result-wrapper {
    background: rgba(255,255,255,0.02);
    border: 1px solid #1e1e3a;
    border-radius: 20px;
    padding: 2rem;
    margin-top: 1rem;
}

.result-title {
    font-size: 1rem;
    font-weight: 600;
    color: #94a3b8;
    margin-bottom: 1.5rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

/* ── Progress bar ── */
.stProgress > div > div > div > div {
    background: linear-gradient(90deg, #6366f1, #8b5cf6) !important;
    border-radius: 10px !important;
}

.stProgress > div > div {
    background: #1e1e3a !important;
    border-radius: 10px !important;
}

/* ── Alert boxes ── */
.stAlert {
    border-radius: 12px !important;
    border: none !important;
}

/* ── Divider ── */
hr { border-color: #1e1e3a !important; }

/* ── Radio & Checkbox ── */
[data-testid="stRadio"] label, [data-testid="stCheckbox"] label {
    color: #c4c4e0 !important;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_artifacts():
    for p in [MODEL_PATH, SCALER_PATH, FEATURE_COLUMNS_PATH]:
        if not p.exists():
            raise FileNotFoundError(f"Missing: {p}. Run model.ipynb first.")
    model = load_model(MODEL_PATH)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    with open(FEATURE_COLUMNS_PATH, "r", encoding="utf-8") as f:
        feature_columns = json.load(f)
    return model, scaler, feature_columns


try:
    model, scaler, feature_columns = load_artifacts()
except Exception as error:
    st.error(str(error))
    st.stop()


# ── Sidebar ──
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <div class="sidebar-brand-icon">⚡</div>
        <div class="sidebar-brand-text">ChurnAI</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section"><div class="sidebar-section-title">🌍 Demographics</div>', unsafe_allow_html=True)
    geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
    gender = st.radio("Gender", ["Female", "Male"], horizontal=True)
    age = st.slider("Age", 18, 100, 40)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section"><div class="sidebar-section-title">💳 Financials</div>', unsafe_allow_html=True)
    credit_score = st.slider("Credit Score", 300, 850, 600)
    balance = st.number_input("Balance ($)", 0.0, 250000.0, 60000.0, step=1000.0)
    estimated_salary = st.number_input("Salary ($)", 0.0, 500000.0, 80000.0, step=1000.0)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section"><div class="sidebar-section-title">⚙️ Engagement</div>', unsafe_allow_html=True)
    tenure = st.slider("Tenure (yrs)", 0, 10, 3)
    num_products = st.selectbox("Products", [1, 2, 3, 4])
    col1, col2 = st.columns(2)
    with col1:
        has_cr_card = st.checkbox("Credit Card", value=True)
    with col2:
        is_active_member = st.checkbox("Active", value=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<br/>", unsafe_allow_html=True)
    analyze_button = st.button("⚡ Run Analysis", use_container_width=True)


# ── Main Content ──
st.markdown("""
<div class="topbar">
    <div class="topbar-title">Customer Churn Intelligence</div>
    <div class="topbar-badge">ANN MODEL · LIVE</div>
</div>
""", unsafe_allow_html=True)


if analyze_button:
    raw_row = pd.DataFrame([{
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_products,
        "HasCrCard": 1 if has_cr_card else 0,
        "IsActiveMember": 1 if is_active_member else 0,
        "EstimatedSalary": estimated_salary,
    }])

    processed = raw_row.copy()
    processed["Gender"] = processed["Gender"].map({"Female": 0, "Male": 1})
    processed = pd.get_dummies(processed, columns=["Geography"], drop_first=True)
    processed = processed.reindex(columns=feature_columns, fill_value=0)

    churn_prob = float(model.predict(scaler.transform(processed), verbose=0)[0][0])
    stay_prob = 1.0 - churn_prob
    is_high_risk = churn_prob >= 0.5
    status = "HIGH RISK" if is_high_risk else "LOW RISK"
    risk_cls = "danger" if is_high_risk else "safe"

    st.markdown(f"""
    <div class="result-wrapper">
        <div class="result-title">⚡ Prediction Results</div>
        <div class="result-grid">
            <div class="result-card {risk_cls}">
                <div class="result-label">Churn Probability</div>
                <div class="result-value {risk_cls}">{churn_prob * 100:.1f}%</div>
            </div>
            <div class="result-card safe">
                <div class="result-label">Retention Rate</div>
                <div class="result-value safe">{stay_prob * 100:.1f}%</div>
            </div>
            <div class="result-card info">
                <div class="result-label">Risk Status</div>
                <div class="result-value info">{status}</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br/>", unsafe_allow_html=True)
    st.progress(float(churn_prob))
    st.caption("Risk confidence meter — higher bar = higher churn likelihood")
    st.markdown("<br/>", unsafe_allow_html=True)

    if is_high_risk:
        st.error("🚨 **High Churn Risk Detected** — Immediate retention action recommended. Consider loyalty offers or personalized outreach.")
    else:
        st.success("✅ **Customer is Stable** — Low churn risk. Maintain current engagement strategies to retain this customer.")

else:
    st.markdown("""
    <div class="welcome-card">
        <h2>⚡ Predict Customer Churn</h2>
        <p>
            Fill in the customer profile in the sidebar and click <strong>Run Analysis</strong> 
            to get an AI-powered churn prediction using our trained neural network.
        </p>
        <div class="step-grid">
            <div class="step-item">
                <div class="step-num">01</div>
                <div class="step-label">Set Demographics</div>
            </div>
            <div class="step-item">
                <div class="step-num">02</div>
                <div class="step-label">Enter Financials</div>
            </div>
            <div class="step-item">
                <div class="step-num">03</div>
                <div class="step-label">Run Analysis</div>
            </div>
            <div class="step-item">
                <div class="step-num">04</div>
                <div class="step-label">View Results</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
