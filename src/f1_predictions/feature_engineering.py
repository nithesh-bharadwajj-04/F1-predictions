import logging
from pathlib import Path
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def build_features(clean_csv_path: str, output_dir: str = "data/processed") -> Path:
    """Create leakage-free lag and stint features for lap-time prediction."""
    df = pd.read_csv(clean_csv_path)
    logger.info(f"Loaded {len(df)} clean laps from {clean_csv_path}")

    # Ensure strict chronological ordering within each race, driver, and stint
    df = df.sort_values(by=["Year", "GrandPrix", "Driver", "Stint", "LapNumber"]).reset_index(drop=True)

    group_cols = ["Year", "GrandPrix", "Driver", "Stint"]

    # 1. Previous lap and sector times (strictly shifted by 1 to prevent data leakage)
    df["PrevLapTimeSec"] = df.groupby(group_cols)["LapTimeSec"].shift(1)
    df["PrevSector1TimeSec"] = df.groupby(group_cols)["Sector1TimeSec"].shift(1)
    df["PrevSector2TimeSec"] = df.groupby(group_cols)["Sector2TimeSec"].shift(1)
    df["PrevSector3TimeSec"] = df.groupby(group_cols)["Sector3TimeSec"].shift(1)

    # 2. Rolling 3-lap average of past laps (shifted by 1 first so current lap is excluded)
    df["Rolling3LapMeanSec"] = (
        df.groupby(group_cols)["LapTimeSec"]
        .transform(lambda s: s.shift(1).rolling(window=3, min_periods=1).mean())
    )

    # 3. Pace trend (difference between Lap N-1 and Lap N-2; positive = slowing down)
    df["PrevLapDeltaSec"] = df.groupby(group_cols)["PrevLapTimeSec"].diff(1)

    # 4. Drop rows where lag features are missing (first clean lap of each stint)
    before_drop = len(df)
    feature_required = [
        "PrevLapTimeSec",
        "PrevSector1TimeSec",
        "PrevSector2TimeSec",
        "PrevSector3TimeSec",
        "Rolling3LapMeanSec",
        "TyreLife",
        "Compound",
    ]
    df = df.dropna(subset=feature_required).reset_index(drop=True)
    # Fill PrevLapDeltaSec for the second lap of a stint with 0.0 (no prior delta yet)
    df["PrevLapDeltaSec"] = df["PrevLapDeltaSec"].fillna(0.0)

    logger.info(
        f"Engineered features: {len(df)} rows ready for modeling "
        f"({before_drop - len(df)} stint-start rows dropped due to missing lag)."
    )

    # Select clean subset of columns needed for modeling & analysis
    keep_cols = [
        "Year",
        "GrandPrix",
        "Driver",
        "Team",
        "Stint",
        "LapNumber",
        "TyreLife",
        "Compound",
        "PrevLapTimeSec",
        "PrevSector1TimeSec",
        "PrevSector2TimeSec",
        "PrevSector3TimeSec",
        "Rolling3LapMeanSec",
        "PrevLapDeltaSec",
        "TrackTemp",
        "AirTemp",
        "Humidity",
        "WindSpeed",
        "LapTimeSec",  # Target variable
    ]
    available_cols = [c for c in keep_cols if c in df.columns]
    df_features = df[available_cols]

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    feat_name = Path(clean_csv_path).stem.replace("_clean", "_features")
    file_path = out_path / f"{feat_name}.csv"

    df_features.to_csv(file_path, index=False)
    logger.info(f"Saved feature dataset to {file_path}")
    return file_path


if __name__ == "__main__":
    build_features("data/processed/2024_italian_grand_prix_r_clean.csv")
