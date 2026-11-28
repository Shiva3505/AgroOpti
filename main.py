"""
AgroOpti Main Entry Point.

Runs the complete pipeline:
  Phase 1: Data preprocessing
  Phase 2: PySpark Big Data analytics
  Phase 3: EDA
  Phase 4: ML model training
  Phase 5: Optimization experiments
  Phase 6: Comparison visualization
"""
import sys
import os
import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# Ensure project root is on path
project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))

from src.utils.config_loader import load_config, get_optimization_result_path


def phase1_preprocessing():
    print("\n" + "="*60)
    print("PHASE 1: Data Preprocessing")
    print("="*60)
    from src.data_processing.preprocessing import run_all_preprocessing
    return run_all_preprocessing()


def phase2_spark():
    print("\n" + "="*60)
    print("PHASE 2: PySpark Big Data Analytics")
    print("="*60)
    from src.analytics.spark_analytics import run_spark_analytics
    return run_spark_analytics()


def phase3_eda(spark_results):
    print("\n" + "="*60)
    print("PHASE 3: Exploratory Data Analysis")
    print("="*60)
    import pandas as pd
    from src.analytics.eda import run_eda
    from src.utils.config_loader import get_processed_path

    try:
        cy_df = pd.read_csv(get_processed_path("crop_yield_clean.csv"))
    except Exception:
        cy_df = None
    try:
        cr_df = pd.read_csv(get_processed_path("crop_recommendation_clean.csv"))
    except Exception:
        cr_df = None

    return run_eda(spark_results, cy_df, cr_df)


def phase4_ml():
    print("\n" + "="*60)
    print("PHASE 4: Machine Learning Training")
    print("="*60)
    from src.models.ml_models import run_all_training
    return run_all_training()


def phase5_optimization():
    print("\n" + "="*60)
    print("PHASE 5: Non-Convex Optimization Experiments")
    print("="*60)
    from src.optimization.optimizer import run_comparison
    cfg = load_config()
    comparison = run_comparison(
        crop_index=0,
        n_runs=cfg["optimization"]["n_runs"],
    )
    # Save raw results
    path = get_optimization_result_path("comparison_raw.json")
    serializable = {}
    for algo, stats in comparison.items():
        serializable[algo] = {
            "mean_J": stats["mean_J"],
            "std_J": stats["std_J"],
            "best_J": stats["best_J"],
            "mean_time": stats["mean_time"],
            "best_eval": stats["best_eval"],
            "convergence": stats["convergence"],
        }
    with open(path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"Optimization results saved → {path}")
    return comparison


def phase6_viz(comparison):
    print("\n" + "="*60)
    print("PHASE 6: Optimization Visualization")
    print("="*60)
    from src.optimization.viz_optimization import run_all_viz
    return run_all_viz(comparison)


def main():
    print("╔══════════════════════════════════════════════════════════╗")
    print("║          AgroOpti – Agricultural Decision Support        ║")
    print("║   Big Data Analytics + Non-Convex Optimization          ║")
    print("╚══════════════════════════════════════════════════════════╝")

    # Phase 1
    df_cp, df_cy, df_cr, df_fert = phase1_preprocessing()

    # Phase 2
    spark_results = phase2_spark()

    # Phase 3
    phase3_eda(spark_results)

    # Phase 4
    phase4_ml()

    # Phase 5
    comparison = phase5_optimization()

    # Phase 6
    phase6_viz(comparison)

    print("\n" + "="*60)
    print("AgroOpti pipeline complete!")
    print("Run:  cd AgroOpti && streamlit run app/app.py")
    print("="*60)


if __name__ == "__main__":
    main()
