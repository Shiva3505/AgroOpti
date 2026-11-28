"""
Machine Learning models for AgroOpti.

Modules:
  - Crop yield prediction (Random Forest, XGBoost, MLP surrogate)
  - Crop recommendation (classifier)
  - Fertilizer recommendation (classifier)
"""
import os, sys, joblib, warnings
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config_loader import load_config, get_model_path, get_processed_path

# ── Helpers ──────────────────────────────────────────────────────────────────

def _metrics_regression(y_true, y_pred) -> dict:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def _metrics_classification(y_true, y_pred) -> dict:
    from sklearn.metrics import accuracy_score, classification_report
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "report": classification_report(y_true, y_pred, output_dict=True, zero_division=0),
    }


# ── Yield Prediction ─────────────────────────────────────────────────────────

def train_yield_models(df: pd.DataFrame):
    """
    Train Random Forest, XGBoost, and MLP regressors for crop yield.
    
    Features  : fertilizer, pesticide, area (from crop_yield.csv)
    Target    : yield (kg/ha)
    
    Returns best model (by R²) and all metrics.
    """
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.model_selection import train_test_split
    from xgboost import XGBRegressor

    cfg = load_config()
    rs = cfg["ml"]["random_state"]

    feature_cols = []
    for c in ["fertilizer", "pesticide", "area", "production"]:
        if c in df.columns:
            feature_cols.append(c)

    # Encode categorical: crop, season, state
    df2 = df.copy()
    cat_encoders = {}
    for col in ["crop", "season", "state"]:
        if col in df2.columns:
            le = LabelEncoder()
            df2[col + "_enc"] = le.fit_transform(df2[col].astype(str))
            feature_cols.append(col + "_enc")
            cat_encoders[col] = le

    target = "yield"
    df2 = df2.dropna(subset=feature_cols + [target])

    X = df2[feature_cols].values
    y = df2[target].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["ml"]["test_size"], random_state=rs
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    models = {
        "RandomForest": RandomForestRegressor(
            n_estimators=100, random_state=rs, n_jobs=-1, max_depth=15
        ),
        "XGBoost": XGBRegressor(
            n_estimators=100, random_state=rs, verbosity=0, n_jobs=-1
        ),
        "Ridge (Baseline)": Ridge(),
        "MLP (Surrogate)": MLPRegressor(
            hidden_layer_sizes=(128, 64, 32),
            activation="relu", max_iter=500,
            random_state=rs, early_stopping=True,
        ),
    }

    results = {}
    best_r2 = -np.inf
    best_model = None
    best_name  = None

    for name, model in models.items():
        if "MLP" in name or "Ridge" in name:
            model.fit(X_train_s, y_train)
            preds = model.predict(X_test_s)
        else:
            model.fit(X_train, y_train)
            preds = model.predict(X_test)

        m = _metrics_regression(y_test, preds)
        results[name] = m
        print(f"  {name}: MAE={m['MAE']:.2f}  RMSE={m['RMSE']:.2f}  R²={m['R2']:.4f}")

        if m["R2"] > best_r2:
            best_r2 = m["R2"]
            best_model = model
            best_name  = name

    # Save artifacts
    joblib.dump(best_model,     get_model_path(cfg["ml"]["yield_model_name"]))
    joblib.dump(scaler,         get_model_path(cfg["ml"]["yield_scaler_name"]))
    joblib.dump(cat_encoders,   get_model_path("yield_cat_encoders.pkl"))
    joblib.dump(feature_cols,   get_model_path("yield_feature_cols.pkl"))
    
    # Save MLP separately as optimization surrogate
    mlp = models["MLP (Surrogate)"]
    joblib.dump(mlp, get_model_path(cfg["ml"]["yield_mlp_model_name"]))

    # Feature importance (RF or XGB)
    fi = {}
    for name, model in models.items():
        if hasattr(model, "feature_importances_"):
            fi[name] = dict(zip(feature_cols, model.feature_importances_.tolist()))

    print(f"\n  Best model: {best_name} (R²={best_r2:.4f})")
    return results, best_model, scaler, cat_encoders, feature_cols, fi


# ── Crop Recommendation ──────────────────────────────────────────────────────

def train_crop_recommendation(df: pd.DataFrame):
    """
    Train a Random Forest classifier on Crop_recommendation.csv.
    
    Features : N, P, K, temperature, humidity, ph, rainfall
    Target   : label (crop name)
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.model_selection import train_test_split

    cfg = load_config()
    rs = cfg["ml"]["random_state"]

    feature_cols = ["n", "p", "k", "temperature", "humidity", "ph", "rainfall"]
    df2 = df.dropna(subset=feature_cols + ["label"])

    le = LabelEncoder()
    y = le.fit_transform(df2["label"])
    X = df2[feature_cols].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["ml"]["test_size"], random_state=rs, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    model = RandomForestClassifier(n_estimators=100, random_state=rs, n_jobs=-1)
    model.fit(X_train_s, y_train)
    preds = model.predict(X_test_s)

    metrics = _metrics_classification(y_test, preds)
    print(f"  Crop Recommendation Accuracy: {metrics['accuracy']:.4f}")

    joblib.dump(model,   get_model_path(cfg["ml"]["crop_model_name"]))
    joblib.dump(scaler,  get_model_path(cfg["ml"]["crop_scaler_name"]))
    joblib.dump(le,      get_model_path(cfg["ml"]["crop_encoder_name"]))

    return metrics, model, scaler, le


# ── Fertilizer Recommendation ────────────────────────────────────────────────

def train_fertilizer_recommendation(df: pd.DataFrame):
    """
    Train a Random Forest classifier on the fertilizer dataset.
    Target: Fertilizer_Name
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler, LabelEncoder, OrdinalEncoder
    from sklearn.model_selection import train_test_split

    cfg = load_config()
    rs = cfg["ml"]["random_state"]

    df2 = df.copy()

    # Encode soil type and crop type
    cat_cols = ["Soil_Type", "Crop_Type"]
    oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    df2[cat_cols] = oe.fit_transform(df2[cat_cols].astype(str))

    feature_cols = ["Temperature", "Humidity", "Moisture", "Soil_Type", "Crop_Type", "N", "K", "P"]
    df2 = df2.dropna(subset=feature_cols + ["Fertilizer_Name"])

    # Sample to 100K rows for speed; full 750K increases runtime without benefit on this synthetic data
    if len(df2) > 100000:
        df2 = df2.sample(100000, random_state=rs)

    le = LabelEncoder()
    y = le.fit_transform(df2["Fertilizer_Name"])
    X = df2[feature_cols].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["ml"]["test_size"], random_state=rs, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=50, max_depth=12, min_samples_leaf=10,
        random_state=rs, n_jobs=-1,
    )
    model.fit(X_train_s, y_train)
    preds = model.predict(X_test_s)

    metrics = _metrics_classification(y_test, preds)
    print(f"  Fertilizer Recommendation Accuracy: {metrics['accuracy']:.4f}")

    joblib.dump(model,   get_model_path(cfg["ml"]["fertilizer_model_name"]), compress=3)
    joblib.dump(scaler,  get_model_path(cfg["ml"]["fertilizer_scaler_name"]))
    joblib.dump(le,      get_model_path(cfg["ml"]["fertilizer_encoder_name"]))
    joblib.dump(oe,      get_model_path("fertilizer_ordinal_encoder.pkl"))
    joblib.dump(feature_cols, get_model_path("fertilizer_feature_cols.pkl"))

    return metrics, model, scaler, le, oe


# ── Run all training ─────────────────────────────────────────────────────────

def run_all_training():
    from src.data_processing.preprocessing import (
        clean_crop_yield, clean_crop_recommendation, clean_fertilizer
    )
    from src.data_processing.data_loader import (
        load_crop_yield, load_crop_recommendation, load_fertilizer_train
    )

    print("── Training Yield Models ──")
    cy = clean_crop_yield(load_crop_yield())
    yield_results, *_ = train_yield_models(cy)

    print("\n── Training Crop Recommendation Model ──")
    cr = clean_crop_recommendation(load_crop_recommendation())
    crop_results, *_ = train_crop_recommendation(cr)

    print("\n── Training Fertilizer Recommendation Model ──")
    fert = clean_fertilizer(load_fertilizer_train())
    fert_results, *_ = train_fertilizer_recommendation(fert)

    print("\nAll models trained and saved.")
    return yield_results, crop_results, fert_results


if __name__ == "__main__":
    run_all_training()
