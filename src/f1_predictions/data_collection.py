import logging
from pathlib import Path
import fastf1
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def fetch_race_laps(
    year: int,
    grand_prix: str,
    session_type: str = "R",
    cache_dir: str = "data/raw/fastf1_cache",
    output_dir: str = "data/raw",
) -> Path:
    """Fetch lap timing and weather data for a given F1 session and save as CSV."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_path))

    logger.info(f"Loading {year} {grand_prix} ({session_type})...")
    session = fastf1.get_session(year, grand_prix, session_type)
    # Load laps and weather only (skip high-frequency car telemetry for speed)
    session.load(laps=True, telemetry=False, weather=True, messages=False)

    laps = session.laps.copy()
    weather = session.laps.get_weather_data().reset_index(drop=True)

    # Combine lap timing columns with corresponding weather columns
    laps = laps.reset_index(drop=True)
    weather_cols = ["AirTemp", "Humidity", "Pressure", "Rainfall", "TrackTemp", "WindSpeed"]
    available_weather = [col for col in weather_cols if col in weather.columns]
    combined = pd.concat([laps, weather[available_weather]], axis=1)

    # Add metadata columns so we can separate race weekends later
    combined["Year"] = year
    combined["GrandPrix"] = grand_prix
    combined["SessionType"] = session_type

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    safe_gp_name = grand_prix.lower().replace(" ", "_")
    file_path = out_path / f"{year}_{safe_gp_name}_{session_type.lower()}_raw.csv"

    combined.to_csv(file_path, index=False)
    logger.info(f"Saved {len(combined)} rows to {file_path}")
    return file_path
