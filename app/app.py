"""
AgroOpti Streamlit Dashboard – Main Entry Point
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# Ensure the AgroOpti root is on sys.path
app_dir = Path(__file__).resolve().parent
project_root = app_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import streamlit as st

st.set_page_config(
    page_title="AgroOpti – Agricultural Decision Support",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Premium Styling ───────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1380px;
    }

    .main-header {
        background: linear-gradient(135deg, #0f3d17 0%, #1b5e20 45%, #2e7d32 100%);
        color: #ffffff;
        padding: 1.6rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.6rem;
        box-shadow: 0 10px 28px rgba(27, 94, 32, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.12);
    }
    .main-header h1 {
        margin: 0;
        font-size: 2.05rem;
        font-weight: 800;
        letter-spacing: -0.02em;
    }
    .main-header p {
        margin: 0.4rem 0 0;
        font-size: 0.98rem;
        color: rgba(255, 255, 255, 0.88);
    }

    .kpi-card {
        background: #ffffff;
        border: 1px solid #d9eadc;
        border-top: 4px solid #2e7d32;
        border-radius: 14px;
        padding: 1.15rem 1rem;
        text-align: center;
        box-shadow: 0 4px 14px rgba(15, 61, 23, 0.06);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(15, 61, 23, 0.10);
    }
    .kpi-card .value {
        font-size: 1.85rem;
        font-weight: 800;
        color: #1b5e20;
        line-height: 1.2;
    }
    .kpi-card .label {
        font-size: 0.80rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #546e59;
        margin-top: 6px;
    }

    /* Sidebar polish */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #eff7f0 0%, #e5f2e7 100%);
        border-right: 1px solid #cfe3d2;
    }
    section[data-testid="stSidebar"] .stRadio > div {
        gap: 0.3rem;
    }
    section[data-testid="stSidebar"] .stRadio label {
        background: rgba(255, 255, 255, 0.65);
        border: 1px solid #d4e6d7;
        border-radius: 10px;
        padding: 0.5rem 0.75rem;
        font-weight: 600;
        transition: all 0.15s ease;
    }
    section[data-testid="stSidebar"] .stRadio label:hover {
        background: #ffffff;
        border-color: #2e7d32;
    }

    /* Tabs & Metrics */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #eaf3ec;
        border-radius: 10px 10px 0 0;
        padding: 0.55rem 1.1rem;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #ffffff !important;
        border-top: 3px solid #1b5e20 !important;
        color: #1b5e20 !important;
    }

    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #dcebe0;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
    }

    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #1b5e20, #2e7d32);
        border: none;
        border-radius: 10px;
        font-weight: 600;
        padding: 0.55rem 1.25rem;
        box-shadow: 0 4px 12px rgba(27, 94, 32, 0.22);
    }
</style>
""", unsafe_allow_html=True)

# ── Sidebar Navigation ────────────────────────────────────────────────────────
st.sidebar.markdown("""
<div style="padding: 0.4rem 0 0.6rem;">
  <div style="font-size: 1.55rem; font-weight: 800; color: #1b5e20;">🌾 AgroOpti</div>
  <div style="font-size: 0.82rem; color: #4c6451; font-weight: 500;">
    Big Data &amp; Non-Convex Optimization
  </div>
</div>
""", unsafe_allow_html=True)
st.sidebar.divider()

PAGES = {
    "🏠 Overview":              "pages/01_overview.py",
    "📊 Big Data Analytics":    "pages/02_big_data_analytics.py",
    "🌱 Crop Yield Prediction": "pages/03_yield_prediction.py",
    "🌾 Crop Recommendation":   "pages/04_crop_recommendation.py",
    "🧪 Fertilizer Analysis":   "pages/05_fertilizer.py",
    "⚙️ Resource Optimization": "pages/06_optimization.py",
    "📈 Algorithm Comparison":  "pages/07_algorithm_comparison.py",
    "📄 Reports":               "pages/08_reports.py",
}

page = st.sidebar.radio("Navigate", list(PAGES.keys()), label_visibility="collapsed")

st.sidebar.divider()
st.sidebar.markdown("""
**Platform Stack**
- 🔥 **Big Data:** Apache Spark / Pandas
- 🤖 **ML:** RF · XGBoost · MLP
- 🔬 **Optimization:** PSO · GA · DE
- 📊 **UI:** Plotly · Streamlit
""")

# ── Load Selected Page ────────────────────────────────────────────────────────
page_file = Path(__file__).parent / PAGES[page]
with open(page_file, "r", encoding="utf-8") as f:
    code = f.read()
exec(
    compile(code, str(page_file), "exec"),
    {"__name__": "__main__", "__file__": str(page_file)},
)
