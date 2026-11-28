"""Page 5: Fertilizer Recommendation"""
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

st.markdown("<div class='main-header'><h1>🧪 Fertilizer Recommendation</h1><p>AI-powered fertilizer classification</p></div>", unsafe_allow_html=True)

cfg = load_config()
THEME = "plotly_white"

@st.cache_resource(show_spinner="Loading fertilizer model…")
def load_fert_artifacts():
    try:
        model  = joblib.load(get_model_path(cfg["ml"]["fertilizer_model_name"]))
        scaler = joblib.load(get_model_path(cfg["ml"]["fertilizer_scaler_name"]))
        le     = joblib.load(get_model_path(cfg["ml"]["fertilizer_encoder_name"]))
        oe     = joblib.load(get_model_path("fertilizer_ordinal_encoder.pkl"))
        fcols  = joblib.load(get_model_path("fertilizer_feature_cols.pkl"))
        return model, scaler, le, oe, fcols
    except Exception as e:
        return None, None, None, None, None

model, scaler, le, oe, feat_cols = load_fert_artifacts()

SOIL_TYPES  = ["Sandy", "Loamy", "Black", "Red", "Clayey"]
CROP_TYPES  = ["Maize", "Sugarcane", "Cotton", "Tobacco", "Paddy", "Barley",
               "Wheat", "Millets", "Oil seeds", "Pulses", "Ground Nuts"]

tab1, tab2 = st.tabs(["🔮 Recommend Fertilizer", "📊 Fertilizer Insights"])

# ── Tab 1: Recommendation ─────────────────────────────────────────────────────
with tab1:
    if model is None:
        st.warning("⚠️ Fertilizer model not found. Run `python main.py` first.")
    else:
        st.subheader("Enter Field Conditions")
        col1, col2 = st.columns(2)

        with col1:
            temperature = st.slider("Temperature (°C)",  10,  50, 26)
            humidity    = st.slider("Humidity (%)",       10, 100, 52)
            moisture    = st.slider("Soil Moisture (%)",   0, 100, 38)
            soil_type   = st.selectbox("Soil Type", SOIL_TYPES)

        with col2:
            crop_type = st.selectbox("Crop Type", CROP_TYPES)
            N = st.slider("Nitrogen (N) – kg/ha",    0, 100, 37)
            K = st.slider("Potassium (K) – kg/ha",   0, 100, 0)
            P = st.slider("Phosphorus (P) – kg/ha",  0, 100, 0)

        if st.button("🧪 Recommend Fertilizer", type="primary"):
            try:
                # Encode categorical
                cat_encoded = oe.transform([[soil_type, crop_type]])[0]
                
                raw = {
                    "Temperature": temperature,
                    "Humidity": humidity,
                    "Moisture": moisture,
                    "Soil_Type": cat_encoded[0],
                    "Crop_Type": cat_encoded[1],
                    "N": N, "K": K, "P": P,
                }
                X = np.array([[raw.get(c, 0.0) for c in feat_cols]])
                X_s = scaler.transform(X)

                proba = model.predict_proba(X_s)[0]
                top3_idx    = np.argsort(proba)[-3:][::-1]
                top3_ferts  = le.inverse_transform(top3_idx)
                top3_probs  = proba[top3_idx]

                st.success(f"**Recommended Fertilizer: {top3_ferts[0]}**  ({top3_probs[0]*100:.1f}% confidence)")
                st.caption("⚠️ Note: This model is trained on synthetically generated Kaggle competition data. Treat recommendations as indicative only.")

                fig = px.bar(
                    x=top3_ferts, y=top3_probs * 100,
                    title="Top 3 Fertilizer Recommendations (Confidence %)",
                    labels={"x": "Fertilizer", "y": "Confidence (%)"},
                    color=top3_probs * 100, color_continuous_scale="YlGn", template=THEME,
                )
                st.plotly_chart(fig, use_container_width=True)

                # Input table
                st.subheader("Input Conditions Summary")
                inp = pd.DataFrame({
                    "Parameter": ["Temperature", "Humidity", "Moisture", "Soil Type",
                                  "Crop Type", "N", "K", "P"],
                    "Value": [f"{temperature}°C", f"{humidity}%", f"{moisture}%",
                              soil_type, crop_type,
                              f"{N} kg/ha", f"{K} kg/ha", f"{P} kg/ha"],
                })
                st.table(inp.set_index("Parameter"))

            except Exception as e:
                st.error(f"Prediction error: {e}")

# ── Tab 2: Fertilizer Insights ────────────────────────────────────────────────
with tab2:
    @st.cache_data
    def load_fert():
        try:
            return pd.read_csv(get_processed_path("fertilizer_clean.csv"), nrows=50000)
        except Exception:
            return None

    df = load_fert()
    if df is not None:
        c1, c2 = st.columns(2)
        with c1:
            fc = df["Fertilizer_Name"].value_counts().reset_index()
            fc.columns = ["Fertilizer", "Count"]
            fig = px.pie(fc.head(10), values="Count", names="Fertilizer",
                         title="Fertilizer Distribution", template=THEME)
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            fig2 = px.box(
                df, x="Fertilizer_Name", y="N",
                title="Nitrogen Levels by Fertilizer Type",
                color="Fertilizer_Name", template=THEME,
            )
            fig2.update_layout(xaxis_tickangle=-45, showlegend=False)
            st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Soil Type × Fertilizer Distribution")
        soil_fert = df.groupby(["Soil_Type", "Fertilizer_Name"]).size().reset_index(name="Count")
        fig3 = px.bar(
            soil_fert, x="Soil_Type", y="Count", color="Fertilizer_Name",
            title="Fertilizer Usage by Soil Type",
            barmode="stack", template=THEME,
        )
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.warning("Run the pipeline first to see insights.")
