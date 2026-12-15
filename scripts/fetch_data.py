import logging
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from f1_predictions.data_collection import fetch_race_laps
from f1_predictions.preprocessing import clean_race_laps
from f1_predictions.feature_engineering import build_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

RACES = [
    (2024, "British Grand Prix", "R"),
    (2024, "Italian Grand Prix", "R"),
    (2024, "Azerbaijan Grand Prix", "R"),
    (2024, "United States Grand Prix", "R"),
]


def main():
    feature_dfs = []

    for year, gp, session_type in RACES:
        raw_path = fetch_race_laps(year=year, grand_prix=gp, session_type=session_type)
        clean_path = clean_race_laps(str(raw_path))
        feat_path = build_features(str(clean_path))
        feature_dfs.append(pd.read_csv(feat_path))

    combined = pd.concat(feature_dfs, ignore_index=True)
    combined_path = Path("data/processed/combined_race_features.csv")
    combined.to_csv(combined_path, index=False)
    logger.info(f"Saved combined dataset with {len(combined)} total laps to {combined_path}")


if __name__ == "__main__":
    main()
