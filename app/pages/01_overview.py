"""Page 1: Overview"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from src.utils.config_loader import load_config, get_processed_path

st.markdown("""
<div class='main-header'>
  <h1>🌾 AgroOpti</h1>
  <p>Big Data-Driven Agricultural Decision Support & Resource Optimization Framework</p>
</div>
""", unsafe_allow_html=True)

cfg = load_config()

# ── KPI Cards ─────────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)

@st.cache_data(show_spinner=False)
def load_summary():
    try:
        cp = pd.read_csv(get_processed_path("crop_production_clean.csv"))
        n_records = len(cp)
        n_crops   = cp["Crop"].nunique()
        n_states  = cp["State_Name"].nunique()
        total_prod = cp["Production"].sum() / 1e6  # million tonnes
        n_years   = cp["Crop_Year"].nunique()
        return n_records, n_crops, n_states, total_prod, n_years
    except Exception:
        return "—", "—", "—", "—", "—"

n_records, n_crops, n_states, total_prod, n_years = load_summary()

for col, val, label in zip(
    [c1, c2, c3, c4, c5],
    [f"{n_records:,}" if isinstance(n_records, int) else n_records,
     str(n_crops), str(n_states),
     f"{total_prod:.1f}M T" if isinstance(total_prod, float) else total_prod,
     str(n_years)],
    ["Total Records", "Crop Types", "States Covered", "Total Production", "Years of Data"],
):
    col.markdown(f"""
    <div class='kpi-card'>
      <div class='value'>{val}</div>
      <div class='label'>{label}</div>
    </div>""", unsafe_allow_html=True)

st.divider()

# ── Abstract ──────────────────────────────────────────────────────────────────
col_l, col_r = st.columns([3, 2])
with col_l:
    st.subheader("📋 Abstract")
    st.markdown("""
    **AgroOpti** is a data-driven agricultural decision-support framework integrating:
    
    - 🔥 **Big Data Analytics** using Apache Spark (PySpark) on historical Indian crop production data
    - 🤖 **Machine Learning** models (Random Forest, XGBoost, MLP) for yield prediction, 
      crop recommendation, and fertilizer recommendation
    - 🔬 **Non-Convex Optimization** via PSO, GA, and Differential Evolution to maximize 
      predicted crop yield while minimizing irrigation and fertilizer resource costs

    The system processes over **246,000 agricultural records** and provides an interactive 
    dashboard for data exploration, model inference, and optimization-driven resource planning.
    """)

with col_r:
    st.subheader("🏗️ System Architecture")
    st.markdown("""
    ```
    Kaggle Datasets
         │
         ▼
    Data Ingestion & Cleaning
    (Pandas + PySpark)
         │
         ▼
    Big Data Analytics
    (PySpark SQL + EDA)
         │
         ▼
    Machine Learning
    (RF · XGB · MLP)
         │
         ▼
    Optimization Engine
    (PSO · GA · DE)
         │
         ▼
    Streamlit Dashboard
    ```
    """)

st.divider()

# ── Dataset summary ───────────────────────────────────────────────────────────
st.subheader("📂 Dataset Overview")

datasets = [
    {"Dataset": "Crop Production in India", "Source": "Kaggle", "Records": "~246,091",
     "Key Columns": "State, District, Year, Season, Crop, Area, Production",
     "Purpose": "Historical Big Data analytics"},
    {"Dataset": "Crop Yield (Soil & Weather)", "Source": "Kaggle", "Records": "~17,000",
     "Key Columns": "crop, year, season, state, area, fertilizer, pesticide, yield",
     "Purpose": "Yield prediction, optimization surrogate"},
    {"Dataset": "Fertilizer Competition", "Source": "Kaggle (Synthetic)", "Records": "~750,000",
     "Key Columns": "Temperature, Humidity, Moisture, Soil_Type, Crop_Type, N, K, P, Fertilizer",
     "Purpose": "Fertilizer recommendation classifier"},
    {"Dataset": "Crop Recommendation", "Source": "Kaggle", "Records": "2,200",
     "Key Columns": "N, P, K, temperature, humidity, ph, rainfall, label",
     "Purpose": "Crop suitability classifier"},
]
st.dataframe(pd.DataFrame(datasets), use_container_width=True, hide_index=True)

st.divider()

# ── Project objectives ────────────────────────────────────────────────────────
st.subheader("🎯 Project Objectives")
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("""
    **Big Data Analytics**
    - Process 246K+ records with PySpark
    - State-wise & district-wise analysis
    - Year-wise & seasonal trends
    - Crop area vs production insights
    """)
with col2:
    st.markdown("""
    **Machine Learning**
    - Crop yield prediction (RF, XGBoost, MLP)
    - Crop recommendation classifier
    - Fertilizer recommendation classifier
    - Feature importance analysis
    """)
with col3:
    st.markdown("""
    **Non-Convex Optimization**
    - Mathematical objective: Maximize J(x)
    - PSO, GA, DE implementations
    - Resource constraint satisfaction
    - Multi-algorithm comparison
    """)

st.divider()
st.subheader("⚠️ Assumptions & Limitations")
st.warning("""
- **Irrigation data**: Not present in source datasets. Water allocation (x₁) is treated as a 
  purely optimization decision variable with configurable bounds (100–800 mm).
- **Fertilizer competition data**: Synthetically generated by Kaggle; treated as a 
  recommendation proxy only, not as real farm measurements.
- **Resource unit costs**: User-configurable assumptions (Water: ₹2/mm, N: ₹25/kg, 
  P: ₹30/kg, K: ₹20/kg) — not sourced from live market data.
- **Optimization ranges**: Agronomic bounds are literature-derived estimates for Indian 
  field crops; actual requirements vary significantly by region and variety.
""")
