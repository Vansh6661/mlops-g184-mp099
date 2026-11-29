"""Population Stability Index (PSI) drift detection."""

import numpy as np
import pandas as pd

from wheat_yield.cleaning import clean_data


FEATURES = [
    "rainfall_mm",
    "fertilizer_kg",
    "sowing_delay_days",
    "irrigation_count",
    "soil_ph",
    "farm_acres",
]

EPSILON = 1e-6
N_BINS = 10


def calculate_psi(expected, actual, bins, epsilon=EPSILON):
    """Calculate PSI using fixed bin edges."""

    expected_counts, _ = np.histogram(expected, bins=bins)
    actual_counts, _ = np.histogram(actual, bins=bins)

    expected_pct = expected_counts / len(expected)
    actual_pct = actual_counts / len(actual)

    expected_pct = np.clip(expected_pct, epsilon, None)
    actual_pct = np.clip(actual_pct, epsilon, None)

    psi = np.sum(
        (actual_pct - expected_pct)
        * np.log(actual_pct / expected_pct)
    )

    return float(psi)


def calculate_all_psi(train_df, later_df):
    """Calculate PSI for all selected features."""

    results = {}

    for feature in FEATURES:
        train_values = train_df[feature].dropna().to_numpy()
        later_values = later_df[feature].dropna().to_numpy()

        # Create 10 bins using training data only.
        bins = np.histogram_bin_edges(train_values, bins=N_BINS)

        # Include values outside training range in edge bins.
        bins[0] = -np.inf
        bins[-1] = np.inf

        results[feature] = calculate_psi(
            train_values,
            later_values,
            bins,
        )

    most_drifted = max(results, key=results.get)

    return {
        "psi_scores": results,
        "most_drifted_feature": most_drifted,
    }


def run_psi(train_path, later_path):
    """Load datasets, clean training data and calculate PSI."""

    train_df = pd.read_csv(train_path)
    later_df = pd.read_csv(later_path)

    # Clean training data only.
    train_clean = clean_data(train_df)

    return calculate_all_psi(train_clean, later_df)


if __name__ == "__main__":
    results = run_psi(
        "data/raw/train.csv",
        "data/raw/later.csv",
    )

    print("\nPSI Results:")
    for feature, score in results["psi_scores"].items():
        print(f"{feature}: {score:.6f}")

    print(
        "\nMost drifted feature:",
        results["most_drifted_feature"],
    )