"""
Exploratory Data Analysis module for AgroOpti.

Generates Plotly figures saved to outputs/figures/.
"""
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config_loader import get_figure_path, get_processed_path

THEME = "plotly_white"
COLOR_SEQ = px.colors.qualitative.Set2


def _save(fig, name: str):
    path = get_figure_path(name)
    fig.write_html(path.replace(".png", ".html").replace(".jpg", ".html"))
    try:
        fig.write_image(path if path.endswith(".png") else path + ".png")
    except Exception:
        pass  # kaleido may not be installed; HTML is always saved
    return path


def plot_top_states(state_df: pd.DataFrame, n: int = 15):
    """Bar chart: top N states by total production."""
    top = state_df.nlargest(n, "total_production")
    fig = px.bar(
        top, x="total_production", y="state", orientation="h",
        title=f"Top {n} States by Total Crop Production (Tonnes)",
        labels={"total_production": "Total Production (Tonnes)", "state": "State"},
        color="total_production", color_continuous_scale="Greens",
        template=THEME,
    )
    fig.update_layout(yaxis=dict(autorange="reversed"))
    return _save(fig, "top_states_production.png")


def plot_year_trend(year_df: pd.DataFrame):
    """Line chart: year-wise total production trend."""
    fig = px.line(
        year_df, x="year", y="total_production",
        title="Year-wise Total Crop Production Trend",
        labels={"year": "Year", "total_production": "Total Production (Tonnes)"},
        markers=True, template=THEME,
    )
    fig.update_traces(line_color="#2ecc71", line_width=2.5)
    return _save(fig, "year_trend.png")


def plot_seasonal(seasonal_df: pd.DataFrame):
    """Bar chart: season-wise crop production."""
    fig = px.bar(
        seasonal_df, x="season", y="total_production",
        title="Season-wise Crop Production",
        labels={"season": "Season", "total_production": "Total Production (Tonnes)"},
        color="season", template=THEME,
        color_discrete_sequence=COLOR_SEQ,
    )
    return _save(fig, "seasonal_production.png")


def plot_top_crops(crop_df: pd.DataFrame, n: int = 20):
    """Horizontal bar: top N crops by production."""
    top = crop_df.nlargest(n, "total_production")
    fig = px.bar(
        top, x="total_production", y="crop", orientation="h",
        title=f"Top {n} Crops by Total Production",
        labels={"total_production": "Total Production (Tonnes)", "crop": "Crop"},
        color="total_production", color_continuous_scale="YlGn",
        template=THEME,
    )
    fig.update_layout(yaxis=dict(autorange="reversed"))
    return _save(fig, "top_crops_production.png")


def plot_area_vs_production(df: pd.DataFrame):
    """Scatter: crop area vs production (sample)."""
    sample = df.sample(min(2000, len(df)), random_state=42)
    fig = px.scatter(
        sample, x="Area", y="Production",
        title="Crop Area vs Production",
        labels={"Area": "Area (Ha)", "Production": "Production (Tonnes)"},
        opacity=0.5, color="Season", template=THEME,
        color_discrete_sequence=COLOR_SEQ,
    )
    return _save(fig, "area_vs_production.png")


def plot_yield_distribution(df: pd.DataFrame):
    """Histogram of yield per hectare."""
    df2 = df[df["Yield_per_Ha"].notna() & (df["Yield_per_Ha"] < df["Yield_per_Ha"].quantile(0.99))]
    fig = px.histogram(
        df2, x="Yield_per_Ha", nbins=60,
        title="Distribution of Crop Yield per Hectare",
        labels={"Yield_per_Ha": "Yield (Tonnes / Ha)"},
        color_discrete_sequence=["#27ae60"], template=THEME,
    )
    return _save(fig, "yield_distribution.png")


def plot_state_crop_heatmap(matrix_df: pd.DataFrame):
    """Heatmap: state × crop production."""
    pivot = matrix_df.pivot_table(
        index="state", columns="crop", values="production", aggfunc="sum", fill_value=0
    )
    fig = px.imshow(
        pivot, title="State × Crop Production Heatmap",
        labels={"color": "Production (Tonnes)"},
        color_continuous_scale="Greens", template=THEME,
        aspect="auto",
    )
    return _save(fig, "state_crop_heatmap.png")


def plot_correlation_heatmap(df: pd.DataFrame, title: str = "Correlation Heatmap"):
    """Correlation heatmap for numeric columns."""
    num = df.select_dtypes("number")
    corr = num.corr()
    fig = px.imshow(
        corr, title=title,
        color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
        template=THEME, text_auto=".2f",
    )
    return _save(fig, f"corr_{title.replace(' ', '_').lower()}.png")


def plot_fertilizer_vs_yield(cy_df: pd.DataFrame):
    """Scatter: fertilizer usage vs yield."""
    sample = cy_df.sample(min(1500, len(cy_df)), random_state=42)
    fig = px.scatter(
        sample, x="fertilizer", y="yield",
        title="Fertilizer Usage vs Crop Yield",
        labels={"fertilizer": "Fertilizer (kg/ha)", "yield": "Yield (kg/ha)"},
        opacity=0.5, color="season", template=THEME,
        color_discrete_sequence=COLOR_SEQ,
    )
    return _save(fig, "fertilizer_vs_yield.png")


def plot_npk_distribution(cr_df: pd.DataFrame):
    """Box plots: N, P, K distribution by crop class."""
    fig = make_subplots(rows=1, cols=3, subplot_titles=["Nitrogen", "Phosphorus", "Potassium"])
    crops = cr_df["label"].unique()[:12]
    colors = px.colors.qualitative.Set3

    for i, nutrient in enumerate(["n", "p", "k"]):
        for j, crop in enumerate(crops):
            data = cr_df[cr_df["label"] == crop][nutrient]
            fig.add_trace(
                go.Box(y=data, name=crop, marker_color=colors[j % len(colors)],
                       showlegend=(i == 0)),
                row=1, col=i + 1,
            )

    fig.update_layout(
        title="NPK Distribution by Crop (Recommendation Dataset)",
        template=THEME, height=500,
    )
    return _save(fig, "npk_by_crop.png")


def run_eda(spark_results: dict, cy_df: pd.DataFrame = None, cr_df: pd.DataFrame = None):
    """
    Run the full EDA pipeline.
    
    Args:
        spark_results: dict returned by spark_analytics.run_spark_analytics()
        cy_df: cleaned crop_yield DataFrame
        cr_df: cleaned crop_recommendation DataFrame
    """
    paths = []

    paths.append(plot_top_states(spark_results["state_production"]))
    paths.append(plot_year_trend(spark_results["year_trend"]))
    paths.append(plot_seasonal(spark_results["seasonal"]))
    paths.append(plot_top_crops(spark_results["crop_production"]))
    paths.append(plot_state_crop_heatmap(spark_results["state_crop_matrix"]))

    # Need raw cleaned crop_production for area vs production scatter
    try:
        cp_df = pd.read_csv(get_processed_path("crop_production_clean.csv"))
        paths.append(plot_area_vs_production(cp_df))
        paths.append(plot_yield_distribution(cp_df))
    except Exception:
        pass

    if cy_df is not None:
        paths.append(plot_fertilizer_vs_yield(cy_df))
        paths.append(plot_correlation_heatmap(cy_df, "Crop Yield Dataset Correlation"))

    if cr_df is not None:
        paths.append(plot_npk_distribution(cr_df))

    print(f"EDA complete. {len(paths)} figures saved.")
    return paths
