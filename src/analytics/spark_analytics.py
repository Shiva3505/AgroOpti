"""
PySpark Big Data processing pipeline for AgroOpti.

Demonstrates:
  - Spark DataFrame creation from CSV
  - Filtering and transformations
  - GroupBy and aggregation
  - Spark SQL queries
  - State-wise, crop-wise, seasonal and year-wise analysis

Falls back to Pandas if PySpark/Java not available.
"""
import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config_loader import load_config, get_raw_data_path, get_processed_path


def create_spark_session(app_name: str = "AgroOpti-Spark"):
    """Create and return a memory-efficient local SparkSession."""
    from pyspark.sql import SparkSession

    cfg = load_config()
    spark_cfg = cfg.get("spark", {})

    spark = (
        SparkSession.builder
        .appName(app_name)
        .master(spark_cfg.get("master", "local[2]"))
        .config("spark.driver.memory", spark_cfg.get("driver_memory", "2g"))
        .config("spark.executor.memory", spark_cfg.get("executor_memory", "1g"))
        .config("spark.driver.maxResultSize", spark_cfg.get("max_result_size", "1g"))
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def _run_pandas_analytics(df: pd.DataFrame) -> dict:
    """
    Replicate PySpark analytics using Pandas for environments without Java.
    Produces identical output structure to the PySpark version.
    """
    # Ensure clean columns
    df = df.copy()
    for col in df.select_dtypes("object").columns:
        df[col] = df[col].str.strip()
    df = df.dropna(subset=["Area", "Production"], how="all")
    df["Production"] = df["Production"].fillna(df["Production"].median())
    df["Area"] = df["Area"].fillna(df["Area"].median())
    df = df[(df["Area"] > 0) & (df["Production"] >= 0)]
    df["yield_per_ha"] = df["Production"] / df["Area"]

    total_records = len(df)

    # 1. State-wise production
    state_prod = (
        df.groupby("State_Name")
        .agg(
            record_count=("Production", "count"),
            total_production=("Production", "sum"),
            total_area=("Area", "sum"),
            avg_yield_per_ha=("yield_per_ha", "mean"),
        )
        .reset_index()
        .rename(columns={"State_Name": "state"})
        .sort_values("total_production", ascending=False)
    )

    # 2. District-wise production (top 15)
    district_prod = (
        df.groupby(["District_Name", "State_Name"])["Production"]
        .sum()
        .reset_index()
        .rename(columns={"District_Name": "district", "State_Name": "state",
                         "Production": "total_production"})
        .nlargest(15, "total_production")
    )

    # 3. Crop-wise production
    crop_prod = (
        df.groupby("Crop")
        .agg(
            record_count=("Production", "count"),
            total_production=("Production", "sum"),
            total_area=("Area", "sum"),
            avg_yield_per_ha=("yield_per_ha", "mean"),
        )
        .reset_index()
        .rename(columns={"Crop": "crop"})
        .sort_values("total_production", ascending=False)
    )

    # 4. Year-wise trend
    year_trend = (
        df.groupby("Crop_Year")
        .agg(
            record_count=("Production", "count"),
            total_production=("Production", "sum"),
            total_area=("Area", "sum"),
        )
        .reset_index()
        .rename(columns={"Crop_Year": "year"})
        .sort_values("year")
    )

    # 5. Seasonal production
    seasonal = (
        df.groupby("Season")
        .agg(
            record_count=("Production", "count"),
            total_production=("Production", "sum"),
            total_area=("Area", "sum"),
            avg_yield_per_ha=("yield_per_ha", "mean"),
        )
        .reset_index()
        .rename(columns={"Season": "season"})
        .sort_values("total_production", ascending=False)
    )

    # 6. Top 20 crops by area
    top_crops_area = (
        df.groupby("Crop")["Area"]
        .sum()
        .reset_index()
        .rename(columns={"Crop": "crop", "Area": "total_area"})
        .nlargest(20, "total_area")
    )

    # 7. State × Crop matrix (top 10 × top 10)
    top_states = state_prod.head(10)["state"].tolist()
    top_crops  = crop_prod.head(10)["crop"].tolist()
    state_crop = (
        df[df["State_Name"].isin(top_states) & df["Crop"].isin(top_crops)]
        .groupby(["State_Name", "Crop"])["Production"]
        .sum()
        .reset_index()
        .rename(columns={"State_Name": "state", "Crop": "crop", "Production": "production"})
    )

    # 8. YoY growth per state
    yoy = (
        df.groupby(["State_Name", "Crop_Year"])["Production"]
        .sum()
        .reset_index()
        .rename(columns={"State_Name": "State_Name", "Crop_Year": "Crop_Year"})
    )
    yoy = yoy.sort_values(["State_Name", "Crop_Year"])
    yoy["prev_production"] = yoy.groupby("State_Name")["Production"].shift(1)
    yoy["yoy_growth_pct"] = (
        (yoy["Production"] - yoy["prev_production"]) / yoy["prev_production"] * 100
    )
    yoy = yoy.rename(columns={"Production": "total_production"})

    return {
        "total_records": total_records,
        "state_production": state_prod,
        "district_production": district_prod,
        "crop_production": crop_prod,
        "year_trend": year_trend,
        "seasonal": seasonal,
        "top_crops_area": top_crops_area,
        "state_crop_matrix": state_crop,
        "yoy_growth": yoy,
    }


def run_spark_analytics(spark=None, return_spark=False) -> dict:
    """
    Run the full analytics pipeline.
    
    Attempts PySpark first; falls back to Pandas if PySpark/Java is unavailable.
    Returns a dict of Pandas DataFrames with aggregated results.
    """
    cfg = load_config()
    path = get_raw_data_path(cfg["datasets"]["crop_production"])

    # --- Try PySpark ---
    use_spark = False
    try:
        from pyspark.sql import functions as F
        from pyspark.sql.window import Window
        spark_session = spark or create_spark_session()
        use_spark = True
        print("PySpark available – using distributed processing.")
    except (ImportError, Exception) as e:
        print(f"PySpark not available ({e}). Using Pandas fallback for analytics.")

    if use_spark:
        return _run_spark_mode(spark_session, path, return_spark)
    else:
        df_raw = pd.read_csv(path, low_memory=False)
        total = len(df_raw)
        print(f"Loaded {total:,} records with Pandas.")
        results = _run_pandas_analytics(df_raw)
        # Save aggregations
        for key, pdf in results.items():
            if isinstance(pdf, pd.DataFrame):
                out = get_processed_path(f"spark_{key}.csv")
                pdf.to_csv(out, index=False)
        print("Analytics complete (Pandas mode).")
        return results


def _run_spark_mode(spark, path, return_spark):
    """Run analytics using PySpark."""
    from pyspark.sql import functions as F
    from pyspark.sql.window import Window

    df = (
        spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .csv(path)
    )
    for field in df.schema.fields:
        if str(field.dataType) == "StringType()":
            df = df.withColumn(field.name, F.trim(F.col(field.name)))

    total_records = df.count()
    print(f"Loaded {total_records:,} records from PySpark.")

    df.createOrReplaceTempView("crop_production")

    state_prod = spark.sql("""
        SELECT State_Name AS state, COUNT(*) AS record_count,
               SUM(Production) AS total_production, SUM(Area) AS total_area,
               AVG(Production/NULLIF(Area,0)) AS avg_yield_per_ha
        FROM crop_production
        WHERE Production IS NOT NULL AND Area > 0
        GROUP BY State_Name ORDER BY total_production DESC
    """).toPandas()

    district_prod = spark.sql("""
        SELECT District_Name AS district, State_Name AS state,
               SUM(Production) AS total_production
        FROM crop_production WHERE Production IS NOT NULL
        GROUP BY District_Name, State_Name ORDER BY total_production DESC LIMIT 15
    """).toPandas()

    crop_prod = spark.sql("""
        SELECT Crop AS crop, COUNT(*) AS record_count,
               SUM(Production) AS total_production, SUM(Area) AS total_area,
               AVG(Production/NULLIF(Area,0)) AS avg_yield_per_ha
        FROM crop_production WHERE Production IS NOT NULL AND Area > 0
        GROUP BY Crop ORDER BY total_production DESC
    """).toPandas()

    year_trend = spark.sql("""
        SELECT Crop_Year AS year, COUNT(*) AS record_count,
               SUM(Production) AS total_production, SUM(Area) AS total_area
        FROM crop_production WHERE Production IS NOT NULL
        GROUP BY Crop_Year ORDER BY Crop_Year
    """).toPandas()

    seasonal = spark.sql("""
        SELECT Season AS season, COUNT(*) AS record_count,
               SUM(Production) AS total_production, SUM(Area) AS total_area,
               AVG(Production/NULLIF(Area,0)) AS avg_yield_per_ha
        FROM crop_production WHERE Production IS NOT NULL AND Area > 0
        GROUP BY Season ORDER BY total_production DESC
    """).toPandas()

    top_crops_area = spark.sql("""
        SELECT Crop AS crop, SUM(Area) AS total_area
        FROM crop_production WHERE Area IS NOT NULL
        GROUP BY Crop ORDER BY total_area DESC LIMIT 20
    """).toPandas()

    top_states = [r["state"] for _, r in state_prod.head(10).iterrows()]
    top_crops  = [r["crop"]  for _, r in crop_prod.head(10).iterrows()]
    state_crop = spark.sql(f"""
        SELECT State_Name AS state, Crop AS crop, SUM(Production) AS production
        FROM crop_production
        WHERE State_Name IN ({','.join(["'"+s+"'" for s in top_states])})
          AND Crop IN ({','.join(["'"+c+"'" for c in top_crops])})
          AND Production IS NOT NULL
        GROUP BY State_Name, Crop
    """).toPandas()

    df_w = df.filter((F.col("Area") > 0) & F.col("Production").isNotNull()
                     ).withColumn("yield_per_ha", F.col("Production") / F.col("Area"))
    win = Window.partitionBy("State_Name").orderBy("Crop_Year")
    df_growth = df_w.groupBy("State_Name", "Crop_Year").agg(
        F.sum("Production").alias("total_production")
    ).withColumn("prev_production", F.lag("total_production").over(win)
    ).withColumn("yoy_growth_pct",
        (F.col("total_production") - F.col("prev_production")) / F.col("prev_production") * 100
    )
    yoy_growth = df_growth.toPandas()

    results = {
        "total_records": total_records,
        "state_production": state_prod,
        "district_production": district_prod,
        "crop_production": crop_prod,
        "year_trend": year_trend,
        "seasonal": seasonal,
        "top_crops_area": top_crops_area,
        "state_crop_matrix": state_crop,
        "yoy_growth": yoy_growth,
    }

    for key, pdf in results.items():
        if isinstance(pdf, pd.DataFrame):
            pdf.to_csv(get_processed_path(f"spark_{key}.csv"), index=False)

    if not return_spark:
        spark.stop()
    if return_spark:
        return results, spark
    return results


if __name__ == "__main__":
    results = run_spark_analytics()
    print("\nAnalytics complete.")
    for k, v in results.items():
        if isinstance(v, pd.DataFrame):
            print(f"  {k}: {v.shape}")
        else:
            print(f"  {k}: {v}")
