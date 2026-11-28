"""Data cleaning and preprocessing pipelines for each dataset."""
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config_loader import load_config, get_processed_path


# ── Crop Production ─────────────────────────────────────────────────────────

def clean_crop_production(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean crop_production.csv.
    
    Steps:
    - Strip whitespace from string columns.
    - Drop rows where both Area and Production are NaN.
    - Fill remaining NaN Production with median per Crop.
    - Remove duplicates.
    - Standardise Season labels.
    - Compute Yield_per_Ha where possible.
    """
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    # Strip strings
    for col in df.select_dtypes("object").columns:
        df[col] = df[col].str.strip()

    # Drop rows missing both area and production
    df = df.dropna(subset=["Area", "Production"], how="all")

    # Fill missing Production with per-crop median
    df["Production"] = df.groupby("Crop")["Production"].transform(
        lambda x: x.fillna(x.median())
    )
    # Fill remaining with global median
    df["Production"] = df["Production"].fillna(df["Production"].median())
    df["Area"] = df["Area"].fillna(df["Area"].median())

    # Remove duplicates
    df = df.drop_duplicates()

    # Standardise Season labels
    season_map = {
        "kharif": "Kharif", "rabi": "Rabi", "whole year": "Whole Year",
        "summer": "Summer", "winter": "Winter", "autumn": "Autumn",
        "kharif     ": "Kharif", "rabi     ": "Rabi",
    }
    df["Season"] = df["Season"].str.strip().str.lower().map(
        lambda s: season_map.get(s, s.title() if isinstance(s, str) else s)
    )

    # Compute yield per hectare
    df["Yield_per_Ha"] = np.where(df["Area"] > 0, df["Production"] / df["Area"], np.nan)

    # Remove unrealistic yields (> 99.9th percentile)
    upper = df["Yield_per_Ha"].quantile(0.999)
    df = df[df["Yield_per_Ha"].isna() | (df["Yield_per_Ha"] <= upper)]

    # Remove zero or negative area/production
    df = df[(df["Area"] > 0) & (df["Production"] >= 0)]

    df = df.reset_index(drop=True)
    return df


# ── Crop Yield (Soil & Weather) ──────────────────────────────────────────────

def clean_crop_yield(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean crop_yield.csv.
    
    Columns: crop, year, season, state, area, production, fertilizer, pesticide, yield
    """
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    for col in df.select_dtypes("object").columns:
        df[col] = df[col].str.strip()

    # Drop rows where yield target is missing
    df = df.dropna(subset=["yield"])

    # Fill numeric NaNs with median
    for col in ["fertilizer", "pesticide", "area", "production"]:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    # Remove duplicates
    df = df.drop_duplicates()

    # Clip extreme yield values (beyond 99.9th percentile)
    upper = df["yield"].quantile(0.999)
    df = df[df["yield"] <= upper]

    # Ensure positive values
    df = df[(df["area"] > 0) & (df["yield"] >= 0)]

    df = df.reset_index(drop=True)
    return df


# ── Crop Recommendation ──────────────────────────────────────────────────────

def clean_crop_recommendation(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean Crop_recommendation.csv.
    Columns: N, P, K, temperature, humidity, ph, rainfall, label
    """
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    df = df.dropna()
    df = df.drop_duplicates()

    # Basic range validation (agronomic literature ranges)
    df = df[
        (df["n"].between(0, 200)) &
        (df["p"].between(0, 200)) &
        (df["k"].between(0, 200)) &
        (df["temperature"].between(0, 55)) &
        (df["humidity"].between(0, 100)) &
        (df["ph"].between(0, 14)) &
        (df["rainfall"].between(0, 3000))
    ]

    df = df.reset_index(drop=True)
    return df


# ── Fertilizer Dataset ───────────────────────────────────────────────────────

def clean_fertilizer(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean fertilizer train.csv.
    Note: This is synthetic competition data. Target = 'Fertilizer Name'.
    """
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    # Rename for consistency
    rename = {
        "Temparature": "Temperature",   # note: typo in original
        "Humidity": "Humidity",
        "Moisture": "Moisture",
        "Soil Type": "Soil_Type",
        "Crop Type": "Crop_Type",
        "Nitrogen": "N",
        "Potassium": "K",
        "Phosphorous": "P",
        "Fertilizer Name": "Fertilizer_Name",
    }
    df = df.rename(columns=rename)

    for col in df.select_dtypes("object").columns:
        df[col] = df[col].str.strip()

    df = df.dropna()
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "id"])
    df = df.reset_index(drop=True)
    return df


# ── Save helpers ─────────────────────────────────────────────────────────────

def save_processed(df: pd.DataFrame, filename: str):
    """Save a cleaned DataFrame to the processed data directory."""
    path = get_processed_path(filename)
    df.to_csv(path, index=False)
    print(f"Saved → {path}  ({len(df):,} rows)")


def run_all_preprocessing():
    """Run the complete preprocessing pipeline and save outputs."""
    from src.data_processing.data_loader import (
        load_crop_production, load_crop_yield,
        load_crop_recommendation, load_fertilizer_train,
    )

    print("── Crop Production ──")
    df_cp = clean_crop_production(load_crop_production())
    save_processed(df_cp, "crop_production_clean.csv")

    print("── Crop Yield ──")
    df_cy = clean_crop_yield(load_crop_yield())
    save_processed(df_cy, "crop_yield_clean.csv")

    print("── Crop Recommendation ──")
    df_cr = clean_crop_recommendation(load_crop_recommendation())
    save_processed(df_cr, "crop_recommendation_clean.csv")

    print("── Fertilizer ──")
    df_fert = clean_fertilizer(load_fertilizer_train())
    save_processed(df_fert, "fertilizer_clean.csv")

    print("\nAll preprocessing complete.")
    return df_cp, df_cy, df_cr, df_fert


if __name__ == "__main__":
    run_all_preprocessing()
