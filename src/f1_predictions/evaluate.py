import logging
import sys
from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from f1_predictions.train import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    add_relative_features,
    build_preprocessor,
    evaluate_predictions,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def run_multi_gp_evaluation(
    features_csv_path: str = "data/processed/combined_race_features.csv",
    output_csv: str = "data/processed/all_gp_predictions.csv",
) -> None:
    """Generate strict out-of-sample predictions for every Grand Prix via Leave-One-GP-Out."""
    df = pd.read_csv(features_csv_path)
    df = add_relative_features(df)

    all_preds = []
    gp_summaries = []

    for held_out_gp in sorted(df["GrandPrix"].unique()):
        train_df = df[df["GrandPrix"] != held_out_gp].copy()
        test_df = df[df["GrandPrix"] == held_out_gp].copy()

        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "regressor",
                    RandomForestRegressor(
                        n_estimators=200, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1
                    ),
                ),
            ]
        )
        pipeline.fit(train_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES], train_df["TargetDeltaSec"])

        test_df["PredictedDeltaSec"] = pipeline.predict(test_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
        test_df["PredictedLapTimeSec"] = test_df["PrevLapTimeSec"] + test_df["PredictedDeltaSec"]
        test_df["ErrorSec"] = test_df["PredictedLapTimeSec"] - test_df["LapTimeSec"]
        test_df["AbsErrorSec"] = test_df["ErrorSec"].abs()

        metrics = evaluate_predictions(test_df["LapTimeSec"], test_df["PredictedLapTimeSec"])
        baseline = evaluate_predictions(test_df["LapTimeSec"], test_df["PrevLapTimeSec"].values)
        gp_summaries.append(
            {
                "GrandPrix": held_out_gp,
                "Laps": len(test_df),
                "Baseline_MAE": baseline["MAE_sec"],
                "Model_MAE": metrics["MAE_sec"],
                "Model_RMSE": metrics["RMSE_sec"],
                "Model_R2": metrics["R2"],
            }
        )
        all_preds.append(test_df)

    summary_df = pd.DataFrame(gp_summaries)
    print("\n=== Leave-One-Grand-Prix-Out (Unseen Circuit) Evaluation ===")
    print(summary_df.to_string(index=False))

    combined_preds = pd.concat(all_preds, ignore_index=True)
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined_preds.to_csv(out_path, index=False)
    logger.info(f"Saved {len(combined_preds)} out-of-sample predictions across all GPs to {out_path}")

if __name__ == "__main__":
    run_multi_gp_evaluation()
