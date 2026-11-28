"""Data loading and schema inspection utilities."""
import pandas as pd
import numpy as np
import os
import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config_loader import load_config, get_raw_data_path, get_processed_path


def load_crop_production() -> pd.DataFrame:
    """Load and perform basic validation of crop_production.csv."""
    cfg = load_config()
    path = get_raw_data_path(cfg["datasets"]["crop_production"])
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


def load_crop_yield() -> pd.DataFrame:
    """Load crop_yield.csv (soil & weather integrated dataset)."""
    cfg = load_config()
    path = get_raw_data_path(cfg["datasets"]["crop_yield"])
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def load_crop_recommendation() -> pd.DataFrame:
    """Load optional Crop_recommendation.csv."""
    cfg = load_config()
    path = get_raw_data_path(cfg["datasets"]["crop_recommendation"])
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def load_fertilizer_train() -> pd.DataFrame:
    """Load fertilizer competition train.csv."""
    cfg = load_config()
    path = get_raw_data_path(cfg["datasets"]["fertilizer_train"])
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


def load_fertilizer_test() -> pd.DataFrame:
    """Load fertilizer competition test.csv."""
    cfg = load_config()
    path = get_raw_data_path(cfg["datasets"]["fertilizer_test"])
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


def load_state_soil() -> pd.DataFrame:
    """Load state_soil_data.csv."""
    cfg = load_config()
    path = get_raw_data_path(cfg["datasets"]["state_soil"])
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def load_state_weather() -> pd.DataFrame:
    """Load state_weather_data_1997_2020.csv."""
    cfg = load_config()
    path = get_raw_data_path(cfg["datasets"]["state_weather"])
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def inspect_dataset(df: pd.DataFrame, name: str) -> dict:
    """Return a schema report for a DataFrame."""
    report = {
        "name": name,
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": dict(df.dtypes.astype(str)),
        "missing": df.isnull().sum().to_dict(),
        "missing_pct": (df.isnull().mean() * 100).round(2).to_dict(),
        "duplicates": int(df.duplicated().sum()),
        "numeric_stats": df.describe().to_dict() if not df.select_dtypes("number").empty else {},
    }
    return report


def print_report(report: dict):
    """Pretty-print a schema inspection report."""
    print(f"\n{'='*60}")
    print(f"Dataset: {report['name']}")
    print(f"Shape  : {report['shape'][0]:,} rows × {report['shape'][1]} columns")
    print(f"Columns: {report['columns']}")
    print(f"Dtypes : {report['dtypes']}")
    missing_nonzero = {k: v for k, v in report['missing'].items() if v > 0}
    if missing_nonzero:
        print(f"Missing: {missing_nonzero}")
    else:
        print("Missing: None")
    print(f"Duplicates: {report['duplicates']:,}")
    print(f"{'='*60}")
