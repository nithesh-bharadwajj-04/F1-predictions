import json
import logging
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Note: We use relative/scale-invariant features + lagged deltas so trees generalize across circuits
NUMERIC_FEATURES = [
    "LapNumber",
    "TyreLife",
    "PrevLapDeltaSec",
    "PrevRollingDiffSec",
    "TrackTemp",
    "AirTemp",
    "Humidity",
    "WindSpeed",
]
CATEGORICAL_FEATURES = ["Compound"]


def add_relative_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add circuit-agnostic relative pace features and target lap-to-lap delta."""
    df = df.copy()
    # How fast was Lap N-1 compared to the 3-lap rolling average?
    df["PrevRollingDiffSec"] = df["PrevLapTimeSec"] - df["Rolling3LapMeanSec"]
    # Target: change in lap time from Lap N-1 to Lap N
    df["TargetDeltaSec"] = df["LapTimeSec"] - df["PrevLapTimeSec"]
    return df


def evaluate_predictions(y_true_lap: pd.Series, y_pred_lap: np.ndarray) -> dict:
    """Compute standard regression metrics on reconstructed LapTimeSec."""
    mae = float(mean_absolute_error(y_true_lap, y_pred_lap))
    rmse = float(np.sqrt(mean_squared_error(y_true_lap, y_pred_lap)))
    r2 = float(r2_score(y_true_lap, y_pred_lap))
    return {"MAE_sec": round(mae, 4), "RMSE_sec": round(rmse, 4), "R2": round(r2, 4)}


def build_preprocessor() -> ColumnTransformer:
    """Create preprocessing pipeline for numeric and categorical features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def train_and_compare(
    features_csv_path: str = "data/processed/combined_race_features.csv",
    test_gp: str = "United States Grand Prix",
    models_dir: str = "models",
) -> None:
    df = pd.read_csv(features_csv_path)
    df = add_relative_features(df)

    # Group-based split by race weekend
    train_df = df[df["GrandPrix"] != test_gp].copy()
    test_df = df[df["GrandPrix"] == test_gp].copy()

    logger.info(f"Train races: {train_df['GrandPrix'].unique().tolist()} ({len(train_df)} laps)")
    logger.info(f"Test race (unseen circuit): {test_gp} ({len(test_df)} laps)")

    X_train = train_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_train_delta = train_df["TargetDeltaSec"]

    X_test = test_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_test_lap = test_df["LapTimeSec"]
    prev_lap_test = test_df["PrevLapTimeSec"].values

    results = {}

    # 1. Naive Baseline: Delta = 0 (Next lap == Previous lap)
    results["Baseline_PrevLap"] = evaluate_predictions(y_test_lap, prev_lap_test)

    # 2. Candidate ML Models predicting TargetDeltaSec
    models = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(n_estimators=200, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.05, max_depth=3, min_samples_leaf=5, random_state=42
        ),
    }

    best_model_name = None
    best_mae = float("inf")
    best_pipeline = None

    for name, regressor in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", regressor),
            ]
        )
        pipeline.fit(X_train, y_train_delta)
        pred_delta = pipeline.predict(X_test)
        pred_lap_sec = prev_lap_test + pred_delta

        metrics = evaluate_predictions(y_test_lap, pred_lap_sec)
        results[name] = metrics

        if metrics["MAE_sec"] < best_mae:
            best_mae = metrics["MAE_sec"]
            best_model_name = name
            best_pipeline = pipeline

    summary_df = pd.DataFrame(results).T
    print("\n=== Unseen Race Weekend Evaluation via Delta Target (Test: " + test_gp + ") ===")
    print(summary_df.to_string())
    print(f"\nBest ML Model by MAE: {best_model_name} ({best_mae:.4f}s)")

    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, out_dir / "best_lap_time_model.joblib")
    with open(out_dir / "training_metrics.json", "w") as f:
        json.dump(
            {
                "test_gp": test_gp,
                "target_mode": "delta_from_prev_lap",
                "best_model": best_model_name,
                "metrics": results,
            },
            f,
            indent=2,
        )

    logger.info(f"Saved best model ({best_model_name}) and metrics to {out_dir}/")


if __name__ == "__main__":
    train_and_compare()
