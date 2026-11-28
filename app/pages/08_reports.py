"""Page 8: Reports – Download analytics, model results, and optimization outputs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
import pandas as pd
import json
import io
from datetime import datetime
from src.utils.config_loader import load_config, get_processed_path, get_optimization_result_path

st.markdown("<div class='main-header'><h1>📄 Reports</h1><p>Download analytics, predictions and optimization results</p></div>", unsafe_allow_html=True)

cfg = load_config()

def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def to_json_bytes(obj: dict) -> bytes:
    return json.dumps(obj, indent=2).encode("utf-8")


def build_summary_report() -> str:
    """Build a text summary report."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "AgroOpti – Agricultural Decision Support Framework",
        "=" * 60,
        f"Generated: {ts}",
        "",
        "SUMMARY",
        "-------",
        "Project: AgroOpti v1.0",
        "Courses: Big Data Analytics + Non-Convex Optimization",
        "",
        "DATASETS USED",
        "-------------",
        "1. Crop Production in India – ~246,091 records",
        "2. Crop Yield (Soil & Weather) – ~17,000 records",
        "3. Fertilizer Competition (Synthetic) – ~750,000 records",
        "4. Crop Recommendation – 2,200 records",
        "",
        "METHODOLOGY",
        "-----------",
        "Big Data: Apache Spark (PySpark) – distributed aggregation, SQL queries",
        "ML: Random Forest, XGBoost, MLP (yield/crop/fertilizer models)",
        "Optimization: PSO, GA, DE – maximize J(x) = Yield - λ·Cost",
        "",
        "ASSUMPTIONS",
        "-----------",
        "* Irrigation data not in datasets; treated as optimization variable (100-800mm).",
        "* Fertilizer data is Kaggle synthetic; used for recommendation only.",
        "* Resource costs: Water=₹2/mm, N=₹25/kg, P=₹30/kg, K=₹20/kg (user-defined).",
        "* Agronomic bounds: N≤150, P≤100, K≤100 kg/ha (literature-derived estimates).",
        "",
        "DISCLAIMER",
        "----------",
        "AgroOpti provides decision support, not guaranteed agricultural outcomes.",
        "Consult local agronomy experts before making farm-level decisions.",
    ]
    return "\n".join(lines)


st.subheader("📥 Available Downloads")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 📊 Analytics Reports")

    # 1. Crop production cleaned
    try:
        cp_df = pd.read_csv(get_processed_path("crop_production_clean.csv"))
        st.download_button(
            "📥 Crop Production (Cleaned)",
            data=to_csv_bytes(cp_df),
            file_name="crop_production_clean.csv",
            mime="text/csv",
            use_container_width=True,
        )
    except Exception:
        st.warning("Crop production data not ready. Run pipeline first.")

    # 2. State production
    try:
        sp_df = pd.read_csv(get_processed_path("spark_state_production.csv"))
        st.download_button(
            "📥 State-wise Production (Spark)",
            data=to_csv_bytes(sp_df),
            file_name="state_production.csv",
            mime="text/csv",
            use_container_width=True,
        )
    except Exception:
        st.warning("State production data not ready.")

    # 3. Year trend
    try:
        yr_df = pd.read_csv(get_processed_path("spark_year_trend.csv"))
        st.download_button(
            "📥 Year-wise Trends (Spark)",
            data=to_csv_bytes(yr_df),
            file_name="year_trend.csv",
            mime="text/csv",
            use_container_width=True,
        )
    except Exception:
        st.warning("Year trend data not ready.")

    # 4. Summary text report
    report_text = build_summary_report()
    st.download_button(
        "📥 Project Summary Report (.txt)",
        data=report_text.encode("utf-8"),
        file_name="AgroOpti_Summary_Report.txt",
        mime="text/plain",
        use_container_width=True,
    )

with col2:
    st.markdown("### 🔬 Optimization Results")

    # 5. Algorithm comparison CSV
    try:
        cmp_df = pd.read_csv(get_optimization_result_path("algorithm_comparison.csv"))
        st.download_button(
            "📥 Algorithm Comparison (CSV)",
            data=to_csv_bytes(cmp_df),
            file_name="algorithm_comparison.csv",
            mime="text/csv",
            use_container_width=True,
        )
    except Exception:
        st.warning("Optimization results not ready. Run pipeline first.")

    # 6. Raw comparison JSON
    try:
        with open(get_optimization_result_path("comparison_raw.json")) as f:
            raw_json = f.read()
        st.download_button(
            "📥 Optimization Results (JSON)",
            data=raw_json.encode("utf-8"),
            file_name="comparison_raw.json",
            mime="application/json",
            use_container_width=True,
        )
    except Exception:
        st.warning("Raw optimization JSON not ready.")

    # 7. Crop yield cleaned
    try:
        cy_df = pd.read_csv(get_processed_path("crop_yield_clean.csv"))
        st.download_button(
            "📥 Crop Yield Dataset (Cleaned)",
            data=to_csv_bytes(cy_df),
            file_name="crop_yield_clean.csv",
            mime="text/csv",
            use_container_width=True,
        )
    except Exception:
        st.warning("Crop yield data not ready.")

    # 8. Fertilizer cleaned
    try:
        fert_df = pd.read_csv(get_processed_path("fertilizer_clean.csv"))
        # Sample to avoid huge download
        fert_sample = fert_df.sample(min(10000, len(fert_df)), random_state=42)
        st.download_button(
            "📥 Fertilizer Dataset Sample (10K rows)",
            data=to_csv_bytes(fert_sample),
            file_name="fertilizer_clean_sample.csv",
            mime="text/csv",
            use_container_width=True,
        )
    except Exception:
        st.warning("Fertilizer data not ready.")

st.divider()

st.subheader("📋 Data Status")
processed_files = [
    "crop_production_clean.csv", "crop_yield_clean.csv",
    "crop_recommendation_clean.csv", "fertilizer_clean.csv",
    "spark_state_production.csv", "spark_year_trend.csv",
    "spark_seasonal.csv", "spark_crop_production.csv",
]
opt_files = [
    "algorithm_comparison.csv", "comparison_raw.json",
]

status_rows = []
for fname in processed_files:
    try:
        df = pd.read_csv(get_processed_path(fname))
        status_rows.append({"File": fname, "Status": "✅ Ready", "Rows": f"{len(df):,}", "Type": "Processed Data"})
    except Exception:
        status_rows.append({"File": fname, "Status": "❌ Not Generated", "Rows": "—", "Type": "Processed Data"})

for fname in opt_files:
    try:
        path = get_optimization_result_path(fname)
        p = Path(path)
        status_rows.append({"File": fname, "Status": "✅ Ready", "Rows": f"{p.stat().st_size:,} bytes", "Type": "Optimization Output"})
    except Exception:
        status_rows.append({"File": fname, "Status": "❌ Not Generated", "Rows": "—", "Type": "Optimization Output"})

st.dataframe(pd.DataFrame(status_rows), use_container_width=True, hide_index=True)

st.info("💡 To generate all outputs, run: `cd AgroOpti && python main.py`")
