"""
Optimization result visualization module.
Generates comparison plots for PSO, GA, and DE.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config_loader import get_figure_path, get_optimization_result_path

ALGO_COLORS = {"PSO": "#2ecc71", "GA": "#3498db", "DE": "#e74c3c"}
THEME = "plotly_white"


def _save_fig(fig, name: str) -> str:
    path = get_figure_path(name)
    fig.write_html(path.replace(".png", ".html"))
    try:
        fig.write_image(path if path.endswith(".png") else path + ".png")
    except Exception:
        pass
    return path


def plot_convergence(comparison: dict) -> str:
    """Line plot: convergence curves for all algorithms."""
    fig = go.Figure()
    for algo, stats in comparison.items():
        curve = stats["convergence"]
        fig.add_trace(go.Scatter(
            x=list(range(1, len(curve) + 1)),
            y=curve,
            name=algo,
            line=dict(color=ALGO_COLORS[algo], width=2.5),
            mode="lines",
        ))
    fig.update_layout(
        title="Optimization Convergence: PSO vs GA vs DE",
        xaxis_title="Iteration",
        yaxis_title="Best Objective Value J(x)",
        template=THEME,
        legend=dict(title="Algorithm"),
    )
    return _save_fig(fig, "convergence_comparison.png")


def plot_objective_comparison(comparison: dict) -> str:
    """Bar chart: best objective value per algorithm."""
    algos  = list(comparison.keys())
    means  = [comparison[a]["mean_J"]  for a in algos]
    stds   = [comparison[a]["std_J"]   for a in algos]
    colors = [ALGO_COLORS[a] for a in algos]

    fig = go.Figure(go.Bar(
        x=algos, y=means,
        error_y=dict(type="data", array=stds, visible=True),
        marker_color=colors,
        text=[f"{v:.2f}" for v in means], textposition="outside",
    ))
    fig.update_layout(
        title="Mean Objective Value (± Std) Across Runs",
        xaxis_title="Algorithm",
        yaxis_title="Mean J(x)",
        template=THEME,
    )
    return _save_fig(fig, "objective_comparison.png")


def plot_resource_allocation(comparison: dict) -> str:
    """Grouped bar: Water, N, P, K allocation per algorithm."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Water Allocation (mm)", "NPK Allocation (kg/ha)"])

    for algo, stats in comparison.items():
        ev = stats["best_eval"]
        fig.add_trace(go.Bar(
            name=algo, x=[algo], y=[ev["water"]],
            marker_color=ALGO_COLORS[algo], showlegend=False,
        ), row=1, col=1)

        fig.add_trace(go.Bar(
            name=f"{algo}-N", x=["N"], y=[ev["nitrogen"]],
            marker_color=ALGO_COLORS[algo], showlegend=True,
            legendgroup=algo, legendgrouptitle_text=algo,
        ), row=1, col=2)
        fig.add_trace(go.Bar(
            name=f"{algo}-P", x=["P"], y=[ev["phosphorus"]],
            marker_color=ALGO_COLORS[algo], showlegend=False,
            legendgroup=algo,
        ), row=1, col=2)
        fig.add_trace(go.Bar(
            name=f"{algo}-K", x=["K"], y=[ev["potassium"]],
            marker_color=ALGO_COLORS[algo], showlegend=False,
            legendgroup=algo,
        ), row=1, col=2)

    fig.update_layout(
        title="Optimized Resource Allocation by Algorithm",
        barmode="group", template=THEME,
    )
    return _save_fig(fig, "resource_allocation.png")


def plot_yield_comparison(comparison: dict, baseline_yield: float = None) -> str:
    """Bar: predicted yield per algorithm, with optional baseline."""
    algos  = list(comparison.keys())
    yields = [comparison[a]["best_eval"]["predicted_yield"] for a in algos]
    colors = [ALGO_COLORS[a] for a in algos]

    fig = go.Figure()
    if baseline_yield is not None:
        fig.add_hline(y=baseline_yield, line_dash="dash", line_color="gray",
                      annotation_text=f"Baseline: {baseline_yield:.1f}", annotation_position="top right")
    fig.add_trace(go.Bar(
        x=algos, y=yields,
        marker_color=colors,
        text=[f"{v:.1f} kg/ha" for v in yields], textposition="outside",
    ))
    fig.update_layout(
        title="Predicted Crop Yield per Algorithm",
        xaxis_title="Algorithm",
        yaxis_title="Predicted Yield (kg/ha)",
        template=THEME,
    )
    return _save_fig(fig, "yield_comparison.png")


def plot_cost_breakdown(comparison: dict) -> str:
    """Stacked bar: resource cost breakdown."""
    algos = list(comparison.keys())
    rows = []
    for algo in algos:
        ev = comparison[algo]["best_eval"]
        rows.append({
            "Algorithm": algo,
            "Water Cost": ev["water_cost"],
            "N Cost": ev["nitrogen_cost"],
            "P Cost": ev["phosphorus_cost"],
            "K Cost": ev["potassium_cost"],
        })
    df = pd.DataFrame(rows)

    fig = go.Figure()
    for col, color in zip(
        ["Water Cost", "N Cost", "P Cost", "K Cost"],
        ["#1abc9c", "#3498db", "#9b59b6", "#e67e22"]
    ):
        fig.add_trace(go.Bar(name=col, x=df["Algorithm"], y=df[col], marker_color=color))

    fig.update_layout(
        barmode="stack",
        title="Resource Cost Breakdown by Algorithm (₹)",
        xaxis_title="Algorithm",
        yaxis_title="Cost (₹)",
        template=THEME,
    )
    return _save_fig(fig, "cost_breakdown.png")


def plot_exec_time(comparison: dict) -> str:
    """Bar: execution time per algorithm."""
    algos = list(comparison.keys())
    times = [comparison[a]["mean_time"] for a in algos]
    fig = go.Figure(go.Bar(
        x=algos, y=times,
        marker_color=[ALGO_COLORS[a] for a in algos],
        text=[f"{t:.2f}s" for t in times], textposition="outside",
    ))
    fig.update_layout(
        title="Mean Execution Time per Algorithm",
        xaxis_title="Algorithm",
        yaxis_title="Time (seconds)",
        template=THEME,
    )
    return _save_fig(fig, "exec_time.png")


def save_comparison_csv(comparison: dict) -> str:
    """Save comparison summary to CSV."""
    rows = []
    for algo, stats in comparison.items():
        ev = stats["best_eval"]
        rows.append({
            "Algorithm": algo,
            "Best_J": stats["best_J"],
            "Mean_J": stats["mean_J"],
            "Std_J": stats["std_J"],
            "Mean_Time_s": stats["mean_time"],
            "Predicted_Yield": ev["predicted_yield"],
            "Water_mm": ev["water"],
            "Nitrogen_kg_ha": ev["nitrogen"],
            "Phosphorus_kg_ha": ev["phosphorus"],
            "Potassium_kg_ha": ev["potassium"],
            "Total_Cost_INR": ev["resource_cost"],
        })
    df = pd.DataFrame(rows)
    path = get_optimization_result_path("algorithm_comparison.csv")
    df.to_csv(path, index=False)
    print(f"Comparison saved → {path}")
    return path


def run_all_viz(comparison: dict, baseline_yield: float = None):
    """Run all visualization functions and return list of paths."""
    paths = [
        plot_convergence(comparison),
        plot_objective_comparison(comparison),
        plot_resource_allocation(comparison),
        plot_yield_comparison(comparison, baseline_yield),
        plot_cost_breakdown(comparison),
        plot_exec_time(comparison),
        save_comparison_csv(comparison),
    ]
    return paths
