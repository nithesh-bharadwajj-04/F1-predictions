import logging
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from f1_predictions.predict import generate_predictions

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def run_error_analysis(
    features_csv_path: str = "data/processed/combined_race_features.csv",
    test_gp: str = "United States Grand Prix",
    output_csv: str = "data/processed/test_predictions.csv",
) -> None:
    df = pd.read_csv(features_csv_path)
    test_df = df[df["GrandPrix"] == test_gp].copy()

    preds_df = generate_predictions(test_df)

    # 1. Breakdown by Tyre Compound
    compound_summary = (
        preds_df.groupby("Compound")
        .agg(
            Laps=("LapTimeSec", "count"),
            MAE_sec=("AbsErrorSec", "mean"),
            MeanBias_sec=("ErrorSec", "mean"),
        )
        .round(4)
    )
    print(f"\n=== Error Analysis by Tyre Compound ({test_gp}) ===")
    print(compound_summary.to_string())

    # 2. Breakdown by Driver (Top 5 most accurate vs Top 5 highest error)
    driver_summary = (
        preds_df.groupby(["Driver", "Team"])
        .agg(
            Laps=("LapTimeSec", "count"),
            MAE_sec=("AbsErrorSec", "mean"),
            MeanActual_sec=("LapTimeSec", "mean"),
            MeanPred_sec=("PredictedLapTimeSec", "mean"),
        )
        .round(4)
        .sort_values("MAE_sec")
    )
    print(f"\n=== Driver Error Breakdown ({test_gp}) ===")
    print(driver_summary.to_string())

    # Save full predictions for dashboard and inspection
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    preds_df.to_csv(out_path, index=False)
    logger.info(f"Saved detailed test predictions to {out_path}")

if __name__ == "__main__":
    run_error_analysis()
