"""Page 4: Crop Recommendation"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import joblib, warnings
warnings.filterwarnings("ignore")
from src.utils.config_loader import load_config, get_model_path, get_processed_path

st.markdown("<div class='main-header'><h1>🌾 Crop Recommendation</h1><p>Recommend suitable crops based on soil and weather conditions</p></div>", unsafe_allow_html=True)

cfg = load_config()
THEME = "plotly_white"

@st.cache_resource(show_spinner="Loading crop recommendation model…")
def load_crop_artifacts():
    try:
        model  = joblib.load(get_model_path(cfg["ml"]["crop_model_name"]))
        scaler = joblib.load(get_model_path(cfg["ml"]["crop_scaler_name"]))
        le     = joblib.load(get_model_path(cfg["ml"]["crop_encoder_name"]))
        return model, scaler, le
    except Exception:
        return None, None, None

model, scaler, le = load_crop_artifacts()

tab1, tab2 = st.tabs(["🔮 Get Recommendation", "📊 Dataset Insights"])

# ── Tab 1: Recommendation ─────────────────────────────────────────────────────
with tab1:
    if model is None:
        st.warning("⚠️ Crop recommendation model not found. Run `python main.py` first.")
    else:
        st.subheader("Enter Soil & Weather Conditions")
        col1, col2 = st.columns(2)

        with col1:
            N   = st.slider("Nitrogen (N) – kg/ha",   0,  200,  80)
            P   = st.slider("Phosphorus (P) – kg/ha", 0,  200,  40)
            K   = st.slider("Potassium (K) – kg/ha",  0,  200,  40)
            ph  = st.slider("Soil pH",               3.5, 10.0, 6.5, 0.1)

        with col2:
            temp     = st.slider("Temperature (°C)",  5.0,  50.0, 25.0, 0.5)
            humidity = st.slider("Humidity (%)",       0.0, 100.0, 60.0, 1.0)
            rainfall = st.slider("Rainfall (mm)",      0.0, 300.0, 100.0, 5.0)

        if st.button("🌾 Recommend Crop", type="primary"):
            try:
                X = np.array([[N, P, K, temp, humidity, ph, rainfall]])
                X_s = scaler.transform(X)
                
                # Get top-3 predictions with probabilities
                proba = model.predict_proba(X_s)[0]
                top3_idx = np.argsort(proba)[-3:][::-1]
                top3_crops = le.inverse_transform(top3_idx)
                top3_probs = proba[top3_idx]

                st.success(f"**Recommended Crop: {top3_crops[0]}** ({top3_probs[0]*100:.1f}% confidence)")

                # Confidence chart
                fig = px.bar(
                    x=top3_crops, y=top3_probs * 100,
                    title="Top 3 Crop Recommendations (Confidence %)",
                    labels={"x": "Crop", "y": "Confidence (%)"},
                    color=top3_probs * 100, color_continuous_scale="Greens", template=THEME,
                )
                fig.update_layout(showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

                # Show input summary
                st.subheader("Input Summary")
                input_df = pd.DataFrame({
                    "Parameter": ["N (kg/ha)", "P (kg/ha)", "K (kg/ha)", "pH",
                                  "Temperature (°C)", "Humidity (%)", "Rainfall (mm)"],
                    "Value": [N, P, K, ph, temp, humidity, rainfall],
                })
                st.table(input_df.set_index("Parameter"))

            except Exception as e:
                st.error(f"Prediction error: {e}")

# ── Tab 2: Dataset Insights ───────────────────────────────────────────────────
with tab2:
    @st.cache_data
    def load_cr():
        try:
            return pd.read_csv(get_processed_path("crop_recommendation_clean.csv"))
        except Exception:
            return None

    cr_df = load_cr()
    if cr_df is not None:
        st.subheader("Crop-wise NPK Averages")
        avg = cr_df.groupby("label")[["n","p","k","temperature","humidity","ph","rainfall"]].mean().round(1)
        
        # Sort by most N-intensive
        avg = avg.sort_values("n", ascending=False)
        
        fig = px.bar(
            avg.reset_index(), x="label", y=["n", "p", "k"],
            title="Average NPK Requirements by Crop",
            labels={"label": "Crop", "value": "kg/ha", "variable": "Nutrient"},
            barmode="group", template=THEME,
            color_discrete_map={"n": "#2ecc71", "p": "#3498db", "k": "#e67e22"},
        )
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            fig2 = px.scatter(
                cr_df, x="temperature", y="rainfall",
                color="label", title="Temperature vs Rainfall by Crop",
                template=THEME, opacity=0.6,
            )
            st.plotly_chart(fig2, use_container_width=True)
        with col2:
            fig3 = px.box(
                cr_df, x="label", y="ph",
                title="Soil pH Range by Crop",
                template=THEME, color="label",
            )
            fig3.update_layout(xaxis_tickangle=-45, showlegend=False)
            st.plotly_chart(fig3, use_container_width=True)

        st.subheader("Crop-wise Statistics")
        st.dataframe(avg, use_container_width=True)
    else:
        st.warning("Run the pipeline first to see dataset insights.")
