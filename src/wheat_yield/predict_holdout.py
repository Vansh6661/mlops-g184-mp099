"""Generate benchmark holdout predictions using the champion model."""

from pathlib import Path
import mlflow.sklearn
import pandas as pd


def generate_holdout_predictions():
    # 1. Connect to MLflow registry and load current champion
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    model_name = "mp099_wheat_yield"
    model_uri = f"models:/{model_name}@champion"
    print(f"Loading champion model from: {model_uri}")
    model = mlflow.sklearn.load_model(model_uri)

    # 2. Load holdout features (Do NOT clean or drop any row!)
    holdout_path = "data/raw/holdout_features.csv"
    df_holdout = pd.read_csv(holdout_path)

    # Use the exact 8 feature columns as training (no record_id or date)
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

    # 3. Predict yield for all 250 records
    predictions = model.predict(df_holdout[feature_cols])

    # 4. Format DataFrame with exactly two columns: record_id, prediction
    df_preds = pd.DataFrame({
        "record_id": df_holdout["record_id"],
        "prediction": predictions,
    })

    # 5. Save to predictions/holdout_predictions.csv
    output_dir = Path("predictions")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "holdout_predictions.csv"
    df_preds.to_csv(output_path, index=False)
    print(f"Predictions successfully saved to: {output_path}")

    # 6. Verification checks
    print("\n" + "=" * 55)
    print("HOLDOUT VERIFICATION CHECKS:")
    print(f"Total rows: {len(df_preds)} (Expected: 250)")
    print(f"Record IDs identical: {(df_preds['record_id'] == df_holdout['record_id']).all()}")
    print(f"Missing predictions: {df_preds['prediction'].isnull().sum()}")
    print(f"Min prediction:  {df_preds['prediction'].min():.2f} qtl/acre")
    print(f"Mean prediction: {df_preds['prediction'].mean():.2f} qtl/acre")
    print(f"Max prediction:  {df_preds['prediction'].max():.2f} qtl/acre")
    print("=" * 55)


if __name__ == "__main__":
    generate_holdout_predictions()
