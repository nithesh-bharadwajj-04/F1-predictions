from pathlib import Path
import joblib
import pandas as pd
from f1_predictions.train import CATEGORICAL_FEATURES, NUMERIC_FEATURES, add_relative_features

def generate_predictions(
    features_df: pd.DataFrame,
    model_path: str = "models/best_lap_time_model.joblib",
) -> pd.DataFrame:
    """Load trained delta model and predict LapTimeSec for given feature rows."""
    model = joblib.load(Path(model_path))
    df = add_relative_features(features_df)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    df["PredictedDeltaSec"] = model.predict(X)
    df["PredictedLapTimeSec"] = df["PrevLapTimeSec"] + df["PredictedDeltaSec"]
    df["ErrorSec"] = df["PredictedLapTimeSec"] - df["LapTimeSec"]
    df["AbsErrorSec"] = df["ErrorSec"].abs()
    return df
