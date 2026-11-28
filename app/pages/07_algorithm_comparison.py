"""Page 7: Algorithm Comparison"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import json
from src.utils.config_loader import load_config, get_optimization_result_path

st.markdown("<div class='main-header'><h1>📈 Algorithm Comparison</h1><p>PSO vs Genetic Algorithm vs Differential Evolution</p></div>", unsafe_allow_html=True)

THEME = "plotly_white"
ALGO_COLORS = {"PSO": "#2ecc71", "GA": "#3498db", "DE": "#e74c3c"}

@st.cache_data(show_spinner="Loading comparison results…")
def load_comparison():
    try:
        with open(get_optimization_result_path("comparison_raw.json")) as f:
            return json.load(f)
    except Exception:
        return None

comparison = load_comparison()

# ── Run fresh comparison if needed ───────────────────────────────────────────
if comparison is None:
    st.info("No pre-computed results found. Run a fresh comparison below or execute `python main.py`.")
    
    col1, col2, col3 = st.columns(3)
    n_runs  = col1.slider("Independent Runs per Algorithm", 2, 10, 3)
    n_iter  = col2.slider("Iterations", 20, 100, 50, 10)
    crop_i  = col3.number_input("Crop Index", 0, 20, 0)
    
    if st.button("▶️ Run Full Comparison", type="primary"):
        from src.optimization.optimizer import run_comparison
        with st.spinner("Running PSO, GA, DE experiments…"):
            comp_obj = run_comparison(crop_index=int(crop_i), n_runs=int(n_runs))
        # Serialize
        serializable = {}
        for algo, stats in comp_obj.items():
            serializable[algo] = {
                "mean_J": stats["mean_J"], "std_J": stats["std_J"],
                "best_J": stats["best_J"], "mean_time": stats["mean_time"],
                "best_eval": stats["best_eval"], "convergence": stats["convergence"],
            }
        with open(get_optimization_result_path("comparison_raw.json"), "w") as f:
            json.dump(serializable, f, indent=2)
        comparison = serializable
        st.success("Comparison complete! Scroll down to view results.")
        st.cache_data.clear()
        st.rerun()
else:
    # ── Visualizations ────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs(["📉 Convergence", "🏆 Objective Values",
                                       "🌾 Yield & Cost", "⏱️ Execution Time"])

    with tab1:
        fig = go.Figure()
        for algo, stats in comparison.items():
            curve = stats["convergence"]
            fig.add_trace(go.Scatter(
                x=list(range(1, len(curve)+1)), y=curve,
                name=algo, line=dict(color=ALGO_COLORS[algo], width=2.5),
                mode="lines",
            ))
        fig.update_layout(
            title="Algorithm Convergence Curves (Best Run)",
            xaxis_title="Iteration", yaxis_title="Objective Value J(x)",
            template=THEME, legend_title="Algorithm",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Higher is better (we are maximizing J(x) = Predicted Yield − λ × Cost).")

    with tab2:
        algos  = list(comparison.keys())
        means  = [comparison[a]["mean_J"] for a in algos]
        stds   = [comparison[a]["std_J"]  for a in algos]
        bests  = [comparison[a]["best_J"] for a in algos]

        col1, col2 = st.columns(2)
        with col1:
            fig2 = go.Figure(go.Bar(
                x=algos, y=means,
                error_y=dict(type="data", array=stds, visible=True),
                marker_color=[ALGO_COLORS[a] for a in algos],
                text=[f"{v:.2f}" for v in means], textposition="outside",
            ))
            fig2.update_layout(title="Mean Objective Value (± Std)", template=THEME,
                               yaxis_title="Mean J(x)")
            st.plotly_chart(fig2, use_container_width=True)
        with col2:
            fig3 = go.Figure(go.Bar(
                x=algos, y=bests,
                marker_color=[ALGO_COLORS[a] for a in algos],
                text=[f"{v:.2f}" for v in bests], textposition="outside",
            ))
            fig3.update_layout(title="Best Objective Value Achieved", template=THEME,
                               yaxis_title="Best J(x)")
            st.plotly_chart(fig3, use_container_width=True)

        # Summary table
        rows = []
        for algo in algos:
            s = comparison[algo]
            rows.append({
                "Algorithm": algo,
                "Best J(x)": f"{s['best_J']:.4f}",
                "Mean J(x)": f"{s['mean_J']:.4f}",
                "Std J(x)":  f"{s['std_J']:.4f}",
                "Mean Time (s)": f"{s['mean_time']:.2f}",
            })
        st.table(pd.DataFrame(rows).set_index("Algorithm"))

    with tab3:
        yields = [comparison[a]["best_eval"]["predicted_yield"] for a in algos]
        costs  = [comparison[a]["best_eval"]["resource_cost"]   for a in algos]

        col1, col2 = st.columns(2)
        with col1:
            fig4 = go.Figure(go.Bar(
                x=algos, y=yields,
                marker_color=[ALGO_COLORS[a] for a in algos],
                text=[f"{v:.1f}" for v in yields], textposition="outside",
            ))
            fig4.update_layout(title="Predicted Yield per Algorithm (kg/ha)",
                               yaxis_title="Yield (kg/ha)", template=THEME)
            st.plotly_chart(fig4, use_container_width=True)
        with col2:
            fig5 = go.Figure(go.Bar(
                x=algos, y=costs,
                marker_color=[ALGO_COLORS[a] for a in algos],
                text=[f"₹{v:.0f}" for v in costs], textposition="outside",
            ))
            fig5.update_layout(title="Total Resource Cost per Algorithm (₹)",
                               yaxis_title="Cost (₹)", template=THEME)
            st.plotly_chart(fig5, use_container_width=True)

        # Resource breakdown
        resources = ["water", "nitrogen", "phosphorus", "potassium"]
        res_data = {r: [comparison[a]["best_eval"][r] for a in algos] for r in resources}
        res_df = pd.DataFrame(res_data, index=algos)

        fig6 = go.Figure()
        for resource, color in zip(
            resources, ["#1abc9c", "#3498db", "#9b59b6", "#e67e22"]
        ):
            fig6.add_trace(go.Bar(
                name=resource.title(), x=algos, y=res_df[resource],
                marker_color=color,
            ))
        fig6.update_layout(
            barmode="group", title="Optimized Resource Allocation by Algorithm",
            yaxis_title="Amount (mm or kg/ha)", template=THEME,
        )
        st.plotly_chart(fig6, use_container_width=True)

    with tab4:
        times = [comparison[a]["mean_time"] for a in algos]
        fig7 = go.Figure(go.Bar(
            x=algos, y=times,
            marker_color=[ALGO_COLORS[a] for a in algos],
            text=[f"{t:.2f}s" for t in times], textposition="outside",
        ))
        fig7.update_layout(
            title="Mean Execution Time per Algorithm",
            xaxis_title="Algorithm", yaxis_title="Time (seconds)",
            template=THEME,
        )
        st.plotly_chart(fig7, use_container_width=True)
        st.info("""
        **Note on execution times:** Runtimes depend on iteration count and hardware. 
        DE (via scipy) is typically faster per iteration; GA has higher overhead per generation 
        due to crossover/mutation operators. PSO is competitive for medium population sizes.
        """)
