"""Page 2: Big Data Analytics"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.utils.config_loader import get_processed_path

st.markdown("<div class='main-header'><h1>📊 Big Data Analytics</h1><p>PySpark-powered agricultural data insights</p></div>", unsafe_allow_html=True)

THEME = "plotly_white"

@st.cache_data(show_spinner="Loading processed datasets…")
def load_all():
    datasets = {}
    files = {
        "crop_production": "crop_production_clean.csv",
        "state_production": "spark_state_production.csv",
        "year_trend":       "spark_year_trend.csv",
        "seasonal":         "spark_seasonal.csv",
        "crop_prod":        "spark_crop_production.csv",
        "district_prod":    "spark_district_production.csv",
        "state_crop":       "spark_state_crop_matrix.csv",
    }
    for key, fname in files.items():
        try:
            datasets[key] = pd.read_csv(get_processed_path(fname))
        except Exception:
            datasets[key] = None
    return datasets

data = load_all()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📋 Dataset Overview", "🗺️ State Analysis",
    "🌱 Crop Analysis", "📅 Trends", "🌦️ Seasonal"
])

# ── Tab 1: Dataset Overview ───────────────────────────────────────────────────
with tab1:
    cp = data["crop_production"]
    if cp is not None:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Records", f"{len(cp):,}")
        c2.metric("Unique Crops",  f"{cp['Crop'].nunique()}")
        c3.metric("States",        f"{cp['State_Name'].nunique()}")
        c4.metric("Year Range",    f"{int(cp['Crop_Year'].min())}–{int(cp['Crop_Year'].max())}")

        st.subheader("Sample Data")
        st.dataframe(cp.sample(min(500, len(cp)), random_state=42).head(50), use_container_width=True)

        st.subheader("Missing Value Analysis")
        miss = cp.isnull().sum().reset_index()
        miss.columns = ["Column", "Missing Count"]
        miss["Missing %"] = (miss["Missing Count"] / len(cp) * 100).round(2)
        st.dataframe(miss[miss["Missing Count"] > 0], use_container_width=True, hide_index=True)
        if miss["Missing Count"].sum() == 0:
            st.success("No missing values in cleaned dataset.")

        st.subheader("Descriptive Statistics")
        st.dataframe(cp.describe().round(2), use_container_width=True)
    else:
        st.warning("Run `python main.py` to generate processed datasets.")

# ── Tab 2: State Analysis ─────────────────────────────────────────────────────
with tab2:
    sp = data["state_production"]
    if sp is not None:
        n_states = st.slider("Top N States", 5, 29, 15)
        top_states = sp.nlargest(n_states, "total_production")

        fig = px.bar(
            top_states, x="total_production", y="state", orientation="h",
            title=f"Top {n_states} States by Total Crop Production",
            labels={"total_production": "Total Production (Tonnes)", "state": "State"},
            color="total_production", color_continuous_scale="Greens", template=THEME,
        )
        fig.update_layout(yaxis=dict(autorange="reversed"), height=500)
        st.plotly_chart(fig, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            fig2 = px.pie(
                top_states.head(10), values="total_production", names="state",
                title="Top 10 States – Production Share",
                template=THEME,
            )
            st.plotly_chart(fig2, use_container_width=True)
        with col2:
            fig3 = px.bar(
                top_states, x="state", y="avg_yield_per_ha",
                title="Average Yield per Hectare by State",
                labels={"avg_yield_per_ha": "Avg Yield (T/Ha)", "state": "State"},
                color="avg_yield_per_ha", color_continuous_scale="YlGn", template=THEME,
            )
            fig3.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig3, use_container_width=True)

        # Heatmap: state × crop
        sc = data["state_crop"]
        if sc is not None:
            pivot = sc.pivot_table(index="state", columns="crop", values="production", fill_value=0)
            fig4 = px.imshow(
                pivot, title="State × Crop Production Heatmap",
                labels={"color": "Production (T)"},
                color_continuous_scale="Greens", template=THEME, aspect="auto",
            )
            st.plotly_chart(fig4, use_container_width=True)
    else:
        st.warning("Run the PySpark analytics pipeline first (`python main.py`).")

# ── Tab 3: Crop Analysis ──────────────────────────────────────────────────────
with tab3:
    crop_df = data["crop_prod"]
    if crop_df is not None:
        n_crops = st.slider("Top N Crops", 10, 50, 20)
        top_crops = crop_df.nlargest(n_crops, "total_production")

        col1, col2 = st.columns(2)
        with col1:
            fig = px.bar(
                top_crops, x="total_production", y="crop", orientation="h",
                title=f"Top {n_crops} Crops by Total Production",
                color="total_production", color_continuous_scale="YlGn", template=THEME,
            )
            fig.update_layout(yaxis=dict(autorange="reversed"), height=500)
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig2 = px.scatter(
                top_crops, x="total_area", y="avg_yield_per_ha",
                size="total_production", text="crop",
                title="Crop Area vs Average Yield",
                labels={"total_area": "Total Area (Ha)", "avg_yield_per_ha": "Avg Yield (T/Ha)"},
                template=THEME, color="avg_yield_per_ha", color_continuous_scale="Greens",
            )
            st.plotly_chart(fig2, use_container_width=True)

        st.subheader("District-wise Production (Top 15)")
        dp = data["district_prod"]
        if dp is not None:
            fig3 = px.bar(
                dp, x="total_production", y="district", orientation="h",
                title="Top 15 Districts by Total Production",
                color="state", template=THEME,
            )
            fig3.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig3, use_container_width=True)
    else:
        st.warning("Run the pipeline first.")

# ── Tab 4: Year Trends ────────────────────────────────────────────────────────
with tab4:
    yr = data["year_trend"]
    if yr is not None:
        fig = px.line(
            yr, x="year", y="total_production",
            title="Year-wise Total Crop Production Trend (India)",
            labels={"year": "Year", "total_production": "Total Production (Tonnes)"},
            markers=True, template=THEME,
        )
        fig.update_traces(line_color="#2ecc71", line_width=2.5, marker_size=6)
        st.plotly_chart(fig, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            fig2 = px.bar(
                yr, x="year", y="record_count",
                title="Records per Year",
                labels={"year": "Year", "record_count": "Record Count"},
                color="record_count", color_continuous_scale="Blues", template=THEME,
            )
            st.plotly_chart(fig2, use_container_width=True)
        with col2:
            fig3 = px.line(
                yr, x="year", y="total_area",
                title="Year-wise Total Cultivated Area",
                labels={"year": "Year", "total_area": "Total Area (Ha)"},
                markers=True, template=THEME,
            )
            fig3.update_traces(line_color="#3498db")
            st.plotly_chart(fig3, use_container_width=True)
    else:
        st.warning("Run the pipeline first.")

# ── Tab 5: Seasonal ───────────────────────────────────────────────────────────
with tab5:
    seas = data["seasonal"]
    if seas is not None:
        col1, col2 = st.columns(2)
        with col1:
            fig = px.bar(
                seas, x="season", y="total_production",
                title="Season-wise Total Production",
                color="season", template=THEME,
            )
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig2 = px.pie(
                seas, values="total_production", names="season",
                title="Production Share by Season", template=THEME,
            )
            st.plotly_chart(fig2, use_container_width=True)

        fig3 = px.bar(
            seas, x="season", y="avg_yield_per_ha",
            title="Average Yield per Hectare by Season",
            color="avg_yield_per_ha", color_continuous_scale="YlGn", template=THEME,
        )
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.warning("Run the pipeline first.")
