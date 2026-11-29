"""Monitor baseline model (v1) MAE across tehsils on operational data (later.csv).

Group G184, Problem MP099 (Wheat Yield per Acre - Bhopal).
"""

from pathlib import Path
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.wheat_yield.cleaning import clean_data


def load_v1_model():
    """Load model version 1 from MLflow Model Registry."""
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    model_uri = "models:/mp099_wheat_yield/1"
    try:
        print(f"Loading model v1 from {model_uri}...")
        return mlflow.sklearn.load_model(model_uri)
    except Exception as e:
        # Fallback if artifact was not cloned across machines
        print(f"Loading via MLflow failed ({e}), reconstructing exact v1 pipeline...")
        raw_train = pd.read_csv("data/raw/train.csv")
        df_clean = clean_data(raw_train)
        
        feature_cols = [
            "rainfall_mm", "fertilizer_kg", "sowing_delay_days",
            "irrigation_count", "soil_ph", "farm_acres",
            "seed_variety", "tehsil"
        ]
        target_col = "yield_qtl_per_acre"
        
        X = df_clean[feature_cols]
        y = df_clean[target_col]
        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
        
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), ["rainfall_mm", "fertilizer_kg", "sowing_delay_days", "irrigation_count", "soil_ph", "farm_acres"]),
                ("cat", OneHotEncoder(handle_unknown="ignore"), ["seed_variety", "tehsil"]),
            ]
        )
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(n_estimators=100, max_depth=10, min_samples_split=2, random_state=42))
        ])
        pipeline.fit(X_train, y_train)
        return pipeline


def compute_mae_by_tehsil():
    # 1. Load model v1
    model = load_v1_model()

    # 2. Load uncleaned later.csv
    later_path = "data/raw/later.csv"
    print(f"Evaluating raw data from {later_path} (clean() not applied)...")
    df_later = pd.read_csv(later_path)

    feature_cols = [
        "rainfall_mm",
        "fertilizer_kg",
        "sowing_delay_days",
        "irrigation_count",
        "soil_ph",
        "farm_acres",
        "seed_variety",
        "tehsil",
    ]
    target_col = "yield_qtl_per_acre"

    # 3. Calculate MAE for each tehsil
    tehsils = ["Tehsil North", "Tehsil South", "Tehsil West"]
    mae_results = {}

    print("\n" + "=" * 60)
    print("MONITORING AUDIT: Model v1 MAE on later.csv (Per Tehsil)")
    print("=" * 60)

    for tehsil in tehsils:
        sub_df = df_later[df_later["tehsil"] == tehsil]
        y_true = sub_df[target_col]
        y_pred = model.predict(sub_df[feature_cols])
        mae = float(mean_absolute_error(y_true, y_pred))
        mae_results[tehsil] = round(mae, 4)
        print(f"'{tehsil}': {mae:.4f}  (records: {len(sub_df)})")

    # 4. Find worst-served group (highest MAE)
    worst_group = max(mae_results, key=mae_results.get)
    print("-" * 60)
    print(f"worst_served_group: '{worst_group}' with MAE: {mae_results[worst_group]:.4f}")
    print("=" * 60)

    return mae_results, worst_group


if __name__ == "__main__":
    compute_mae_by_tehsil()
