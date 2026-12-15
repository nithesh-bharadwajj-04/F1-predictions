import sys
from pathlib import Path

# Add src/ to Python path so we can import f1_predictions
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from f1_predictions.data_collection import fetch_race_laps


def main():
    fetch_race_laps(year=2024, grand_prix="Italian Grand Prix", session_type="R")


if __name__ == "__main__":
    main()
