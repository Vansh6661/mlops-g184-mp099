"""Retraining pipeline (v2) and Champion-Challenger evaluation for SCSE3040 MLOps."""

import hashlib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.wheat_yield.cleaning import clean_data


def compute_file_sha256(filepath: str) -> str:
    """Compute SHA-256 of raw data file."""
    with open(filepath, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def retrain_and_evaluate():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    client = MlflowClient()

    experiment_name = "wheat_yield_mp099"
    registered_model_name = "mp099_wheat_yield"
    mlflow.set_experiment(experiment_name)

    # 1. Load data
    raw_train_path = "data/raw/train.csv"
    data_sha256 = compute_file_sha256(raw_train_path)

    # Clean train.csv; DO NOT clean later.csv (it is already clean!)
    df_train_raw = pd.read_csv(raw_train_path)
    df_train_clean = clean_data(df_train_raw)

    df_later = pd.read_csv("data/raw/later.csv")

    # 2. Chronological 70/30 split on later.csv
    df_later_sorted = df_later.sort_values("date", kind="stable").reset_index(drop=True)
    split_idx = int(len(df_later_sorted) * 0.7)  # 210 rows
    later_train = df_later_sorted.iloc[:split_idx]
    check_set = df_later_sorted.iloc[split_idx:]  # 90 rows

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

    X_check = check_set[feature_cols]
    y_check = check_set[target_col]

    # 3. Load current champion (v1) and score on check set
    v1_uri = f"models:/{registered_model_name}@champion"
    print(f"Loading current champion (v1) from {v1_uri}...")
    v1_model = mlflow.sklearn.load_model(v1_uri)
    v1_preds = v1_model.predict(X_check)
    mae_v1 = float(mean_absolute_error(y_check, v1_preds))

    # 4. Train v2 on (cleaned train + later_train)
    v2_train_df = pd.concat([df_train_clean, later_train], ignore_index=True)
    X_v2_train = v2_train_df[feature_cols]
    y_v2_train = v2_train_df[target_col]

    numeric_features = [
        "rainfall_mm",
        "fertilizer_kg",
        "sowing_delay_days",
        "irrigation_count",
        "soil_ph",
        "farm_acres",
    ]
    categorical_features = ["seed_variety", "tehsil"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    # Same best settings as v1
    best_params = {"n_estimators": 100, "max_depth": 10, "min_samples_split": 2}
    v2_regressor = RandomForestRegressor(random_state=42, **best_params)
    v2_pipeline = Pipeline(
        steps=[("preprocessor", preprocessor), ("regressor", v2_regressor)]
    )

    v2_pipeline.fit(X_v2_train, y_v2_train)
    v2_preds = v2_pipeline.predict(X_check)
    mae_v2 = float(mean_absolute_error(y_check, v2_preds))

    # 5. Log v2 run to MLflow
    with mlflow.start_run(run_name="v2_retrain_champion_challenger") as run:
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_params(best_params)
        mlflow.log_param("train_data", "cleaned_train_plus_later_70pct")
        mlflow.log_metric("mae_check", mae_v2)
        mlflow.log_metric("mae_v1_check", mae_v1)

        mlflow.sklearn.log_model(
            sk_model=v2_pipeline,
            artifact_path="model",
            serialization_format="cloudpickle",
        )

        v2_version = mlflow.register_model(
            model_uri=f"runs:/{run.info.run_id}/model",
            name=registered_model_name,
        ).version

    # 6. Promotion decision (10% lower MAE rule)
    threshold = 0.9 * mae_v1
    if mae_v2 <= threshold:
        decision = "promote"
        client.set_registered_model_alias(
            name=registered_model_name,
            alias="champion",
            version=v2_version,
        )
        champion_version = v2_version
    else:
        decision = "keep"
        champion_version = "1"

    # 7. Print summary for findings.yaml
    print("\n" + "=" * 60)
    print("RETRAINING AUDIT RESULTS (Copy into findings.yaml):")
    print(f"mae_v1_on_check: {mae_v1:.4f}")
    print(f"mae_v2_on_check: {mae_v2:.4f}")
    print(f"decision: {decision}")
    print(f"champion_version: {champion_version}")
    print("=" * 60)


if __name__ == "__main__":
    retrain_and_evaluate()
