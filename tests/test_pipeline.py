import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from f1_predictions.feature_engineering import build_features
from f1_predictions.train import add_relative_features

def test_no_data_leakage_in_lag_features(tmp_path):
    """Verify PrevLapTimeSec on Lap N equals LapTimeSec from Lap N-1 within a stint."""
    sample = pd.DataFrame(
        {
            "Year":,
            "GrandPrix": ["Test GP", "Test GP", "Test GP"],
            "Driver": ["VER", "VER", "VER"],
            "Team": ["Red Bull", "Red Bull", "Red Bull"],
            "Stint":,
            "LapNumber":,
            "TyreLife":,
            "Compound": ["MEDIUM", "MEDIUM", "MEDIUM"],
            "LapTimeSec": [90.5, 90.2, 90.0],
            "Sector1TimeSec": [30.1, 30.0, 29.9],
            "Sector2TimeSec": [30.2, 30.1, 30.0],
            "Sector3TimeSec": [30.2, 30.1, 30.1],
            "TrackTemp": [35.0, 35.1, 35.2],
            "AirTemp": [25.0, 25.0, 25.1],
            "Humidity": [50.0, 50.0, 50.0],
            "WindSpeed": [2.0, 2.1, 2.0],
        }
    )
    clean_csv = tmp_path / "test_clean.csv"
    sample.to_csv(clean_csv, index=False)

    feat_path = build_features(str(clean_csv), output_dir=str(tmp_path))
    feat_df = pd.read_csv(feat_path)
    feat_df = add_relative_features(feat_df)

    # Lap 2 should be dropped (no prior lap in stint), leaving Laps 3 and 4
    assert len(feat_df) == 2
    assert feat_df.iloc[0]["LapNumber"] == 3
    assert feat_df.iloc[0]["PrevLapTimeSec"] == 90.5
    assert round(feat_df.iloc[0]["TargetDeltaSec"], 4) == -0.3

if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        test_no_data_leakage_in_lag_features(Path(d))
    print("All pipeline leakage checks passed!")
