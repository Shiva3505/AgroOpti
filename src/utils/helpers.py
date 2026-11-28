"""AgroOpti utility helpers."""
import numpy as np
import pandas as pd


def encode_categoricals(df: pd.DataFrame, cols: list) -> tuple:
    """
    Label-encode multiple categorical columns.
    Returns (encoded_df, encoders_dict).
    """
    from sklearn.preprocessing import LabelEncoder
    encoders = {}
    for col in cols:
        if col in df.columns:
            le = LabelEncoder()
            df = df.copy()
            df[col + "_enc"] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
    return df, encoders


def compute_yield_per_ha(df: pd.DataFrame, prod_col="Production",
                          area_col="Area") -> pd.DataFrame:
    """Add a Yield_per_Ha column where Area > 0."""
    df = df.copy()
    df["Yield_per_Ha"] = np.where(
        df[area_col] > 0,
        df[prod_col] / df[area_col],
        np.nan
    )
    return df


def clip_outliers(series: pd.Series, lower_q=0.001, upper_q=0.999) -> pd.Series:
    """Clip a series at the given quantile bounds."""
    lo = series.quantile(lower_q)
    hi = series.quantile(upper_q)
    return series.clip(lo, hi)


def top_n(df: pd.DataFrame, col: str, n: int = 10,
           value_col: str = None) -> pd.DataFrame:
    """Return top N rows sorted by value_col descending."""
    if value_col is None:
        value_col = col
    return df.nlargest(n, value_col)
