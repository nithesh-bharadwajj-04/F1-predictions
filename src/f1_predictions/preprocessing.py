import logging
from pathlib import Path
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

TIME_COLS = ["LapTime", "Sector1Time", "Sector2Time", "Sector3Time"]


def convert_timedeltas_to_seconds(df: pd.DataFrame) -> pd.DataFrame:
    """Convert FastF1 timedelta strings into float seconds."""
    df = df.copy()
    for col in TIME_COLS:
        if col in df.columns:
            df[f"{col}Sec"] = pd.to_timedelta(df[col], errors="coerce").dt.total_seconds()
    return df


def clean_race_laps(raw_csv_path: str, output_dir: str = "data/processed") -> Path:
    """Clean raw F1 race laps by removing pit laps, Lap 1, non-green flags, and outliers."""
    df = pd.read_csv(raw_csv_path)
    initial_count = len(df)
    logger.info(f"Loaded {initial_count} raw rows from {raw_csv_path}")

    # 1. Convert timing columns to seconds
    df = convert_timedeltas_to_seconds(df)

    # 2. Drop rows missing LapTimeSec or Sector times
    df = df.dropna(subset=["LapTimeSec", "Sector1TimeSec", "Sector2TimeSec", "Sector3TimeSec"])

    # 3. Remove Lap 1 (standing start)
    df = df[df["LapNumber"] > 1]

    # 4. Remove pit-in and pit-out laps
    df = df[df["PitInTime"].isna() & df["PitOutTime"].isna()]

    # 5. Keep only green-flag laps (TrackStatus == 1)
    df = df[df["TrackStatus"].astype(str) == "1"]

    # 6. Remove deleted laps if column is present
    if "Deleted" in df.columns:
        df = df[df["Deleted"].fillna(0).astype(bool) == False]

    # 7. Apply 107% threshold rule per race to remove spins/anomalies
    fastest_lap = df["LapTimeSec"].min()
    threshold = fastest_lap * 1.07
    df = df[df["LapTimeSec"] <= threshold]

    # Sort chronologically per driver so lag features in the next step are accurate
    df = df.sort_values(by=["Year", "GrandPrix", "Driver", "LapNumber"]).reset_index(drop=True)

    logger.info(
        f"Cleaned dataset: {len(df)} valid racing laps kept "
        f"({initial_count - len(df)} non-representative laps removed)."
    )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    raw_name = Path(raw_csv_path).stem.replace("_raw", "_clean")
    file_path = out_path / f"{raw_name}.csv"

    df.to_csv(file_path, index=False)
    logger.info(f"Saved cleaned data to {file_path}")
    return file_path


if __name__ == "__main__":
    clean_race_laps("data/raw/2024_italian_grand_prix_r_raw.csv")
