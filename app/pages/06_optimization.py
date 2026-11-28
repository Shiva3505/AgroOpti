"""Page 6: Resource Optimization"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import warnings, time
warnings.filterwarnings("ignore")
from src.utils.config_loader import load_config, get_processed_path

st.markdown("<div class='main-header'><h1>⚙️ Resource Optimization</h1><p>Maximize yield, minimize cost with PSO · GA · DE</p></div>", unsafe_allow_html=True)

cfg = load_config()
THEME = "plotly_white"
ALGO_COLORS = {"PSO": "#2ecc71", "GA": "#3498db", "DE": "#e74c3c"}

@st.cache_data
def get_crop_list():
    try:
        df = pd.read_csv(get_processed_path("crop_yield_clean.csv"))
        return sorted(df["crop"].dropna().unique().tolist())
    except Exception:
        return ["Rice", "Wheat", "Maize", "Sugarcane", "Cotton", "Sorghum"]

crops = get_crop_list()

# ── Mathematical Formulation ──────────────────────────────────────────────────
with st.expander("📐 Mathematical Formulation", expanded=False):
    st.markdown(r"""
    **Decision Variables:**
    - $x_1$: Irrigation water quantity (mm)
    - $x_2$: Nitrogen fertilizer (kg/ha)
    - $x_3$: Phosphorus fertilizer (kg/ha)
    - $x_4$: Potassium fertilizer (kg/ha)
    
    **Objective Function (Maximize):**
    $$J(x) = \hat{Y}(x) - \lambda \cdot C(x)$$
    
    **Resource Cost:**
    $$C(x) = c_w x_1 + c_N x_2 + c_P x_3 + c_K x_4$$
    
    **Constraints:**
    $$0 \leq x_1 \leq W_{\max},\quad 0 \leq x_2 \leq N_{\max},\quad 0 \leq x_3 \leq P_{\max},\quad 0 \leq x_4 \leq K_{\max}$$
    $$C(x) \leq B$$
    
    **Why Non-Convex?** The MLP yield-response surrogate $\hat{Y}(x)$ is composed of nested 
    nonlinear activations (ReLU), creating a non-convex objective landscape with potentially 
    multiple local optima — especially under crop-selection and resource-interaction effects.
    Population-based derivative-free methods (PSO, GA, DE) can escape local optima.
    """)

st.divider()

# ── Sidebar / Inputs ──────────────────────────────────────────────────────────
col_in, col_out = st.columns([1, 2])

with col_in:
    st.subheader("🔧 Optimization Setup")
    sel_crop   = st.selectbox("Select Crop", crops, index=0)
    sel_algo   = st.selectbox("Algorithm", ["PSO", "GA", "DE", "All (Compare)"])
    
    st.markdown("**Resource Constraints**")
    max_water = st.slider("Max Water Available (mm)",     100, 800, 600, 50)
    max_N     = st.slider("Max Nitrogen Available (kg/ha)", 0, 150, 120, 5)
    max_P     = st.slider("Max Phosphorus (kg/ha)",         0, 100,  80, 5)
    max_K     = st.slider("Max Potassium (kg/ha)",          0, 100,  80, 5)
    budget    = st.number_input("Agricultural Budget (₹)", 1000, 50000, 15000, 500)
    
    st.markdown("**Algorithm Parameters**")
    n_iter  = st.slider("Iterations", 20, 100, 50, 10)
    lam     = st.number_input("Cost Trade-off λ", 0.001, 0.1, 0.01, 0.001, format="%.3f")
    
    run_btn = st.button("🚀 Run Optimization", type="primary", use_container_width=True)

with col_out:
    if run_btn:
        from src.optimization.optimizer import AgroObjective, run_pso, run_ga, run_de

        # Get crop index
        try:
            import joblib
            from src.utils.config_loader import get_model_path
            enc = joblib.load(get_model_path("yield_cat_encoders.pkl"))
            crop_idx = int(enc["crop"].transform([sel_crop])[0])
        except Exception:
            crop_idx = 0

        constraints = {
            "max_water":      max_water,
            "max_nitrogen":   max_N,
            "max_phosphorus": max_P,
            "max_potassium":  max_K,
            "budget":         budget,
        }

        # Override lambda
        cfg_local = load_config()
        cfg_local["optimization"]["lambda_cost"] = lam
        cfg_local["optimization"]["n_iterations"] = n_iter

        obj = AgroObjective(crop_index=crop_idx, constraints=constraints)
        obj.lam = lam

        algos_to_run = {
            "PSO": run_pso, "GA": run_ga, "DE": run_de
        } if sel_algo == "All (Compare)" else {sel_algo: {"PSO": run_pso, "GA": run_ga, "DE": run_de}[sel_algo]}

        all_res = {}
        progress = st.progress(0)
        status   = st.empty()

        for i, (algo_name, algo_fn) in enumerate(algos_to_run.items()):
            status.text(f"Running {algo_name}…")
            t0 = time.perf_counter()
            res = algo_fn(obj)
            res["exec_time"] = time.perf_counter() - t0
            all_res[algo_name] = res
            progress.progress((i + 1) / len(algos_to_run))

        status.empty()
        progress.empty()

        # ── Results Display ───────────────────────────────────────────────────
        for algo_name, res in all_res.items():
            ev = res["evaluation"]
            st.subheader(f"✅ {algo_name} Results")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("🌾 Predicted Yield", f"{ev['predicted_yield']:.1f} kg/ha")
            c2.metric("💧 Water",           f"{ev['water']:.0f} mm")
            c3.metric("💰 Total Cost",      f"₹{ev['resource_cost']:.0f}")
            c4.metric("🎯 Objective J",     f"{res['best_J']:.2f}")

            # NPK allocation gauge
            npk_fig = go.Figure()
            for nutrient, val, max_val, color in [
                ("Nitrogen",   ev["nitrogen"],   max_N, "#2ecc71"),
                ("Phosphorus", ev["phosphorus"], max_P, "#3498db"),
                ("Potassium",  ev["potassium"],  max_K, "#e67e22"),
            ]:
                npk_fig.add_trace(go.Bar(
                    name=nutrient, x=[nutrient], y=[val],
                    marker_color=color,
                    text=[f"{val:.1f} kg/ha"], textposition="outside",
                ))
                npk_fig.add_trace(go.Bar(
                    name=f"{nutrient} Limit", x=[nutrient], y=[max_val - val],
                    marker_color=color, opacity=0.2,
                    showlegend=False,
                ))

            npk_fig.update_layout(
                barmode="stack", title=f"{algo_name} – NPK Allocation",
                xaxis_title="Nutrient", yaxis_title="Amount (kg/ha)",
                template=THEME, showlegend=False,
            )
            st.plotly_chart(npk_fig, use_container_width=True)

        # Convergence plot (all algos)
        conv_fig = go.Figure()
        for algo_name, res in all_res.items():
            curve = res["convergence_curve"]
            conv_fig.add_trace(go.Scatter(
                x=list(range(1, len(curve) + 1)), y=curve,
                name=algo_name, line=dict(color=ALGO_COLORS[algo_name], width=2.5),
                mode="lines",
            ))
        conv_fig.update_layout(
            title="Optimization Convergence",
            xaxis_title="Iteration", yaxis_title="Best J(x)",
            template=THEME,
        )
        st.plotly_chart(conv_fig, use_container_width=True)

        # Summary table
        if len(all_res) > 1:
            st.subheader("Algorithm Comparison Summary")
            rows = []
            for algo_name, res in all_res.items():
                ev = res["evaluation"]
                rows.append({
                    "Algorithm": algo_name,
                    "Best J(x)": f"{res['best_J']:.2f}",
                    "Yield (kg/ha)": f"{ev['predicted_yield']:.1f}",
                    "Water (mm)": f"{ev['water']:.0f}",
                    "N (kg/ha)": f"{ev['nitrogen']:.1f}",
                    "P (kg/ha)": f"{ev['phosphorus']:.1f}",
                    "K (kg/ha)": f"{ev['potassium']:.1f}",
                    "Cost (₹)": f"{ev['resource_cost']:.0f}",
                    "Time (s)": f"{res['exec_time']:.2f}",
                })
            st.table(pd.DataFrame(rows).set_index("Algorithm"))
    else:
        st.info("👈 Configure the optimization parameters on the left and click **Run Optimization**.")
        st.markdown("""
        **How it works:**
        1. Select a crop and define resource constraints
        2. Choose PSO, GA, DE, or run all three for comparison
        3. The optimizer finds water & NPK levels that maximize predicted yield while staying within budget
        4. Results show optimized allocations, convergence curves, and cost breakdown
        """)
