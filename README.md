# Formula 1 Lap-Time Prediction Pipeline

An end-to-end machine learning project that uses real Formula 1 race-session timing and weather data (via **FastF1**) to predict next-lap race pace without data leakage.

## Project Overview
- **Goal:** Predict a driver's upcoming lap time (`LapTimeSec`) using only information available before that lap begins (previous lap/sector splits, rolling pace, tyre age, tyre compound, fuel-burn progression, and weather).
- **Key Modeling Insight:** Because circuit lengths vary widely (e.g., ~84s at Monza vs. ~99s at Austin), tree-based models fail to extrapolate raw lap times to unseen tracks. Reformulating the target as **lap-to-lap delta** (`TargetDeltaSec = LapTimeSec - PrevLapTimeSec`) makes features scale-invariant across circuits, enabling **Random Forest** to beat the naive previous-lap baseline on unseen race weekends (`0.3639s` MAE vs. `0.3921s` baseline at the 2024 United States GP, `R² = 0.8333`).

## Repository Structure
```text
F1-predictions/
├── app/
│   └── streamlit_app.py          # Interactive multi-GP visualization dashboard
├── data/
│   ├── raw/                      # FastF1 cache & raw CSVs (gitignored)
│   └── processed/                # Cleaned laps, features, and predictions (gitignored)
├── models/                       # Trained model artifacts & metrics JSON
├── scripts/
│   └── fetch_data.py             # CLI pipeline to fetch, clean, and engineer 4 GPs
├── src/f1_predictions/
│   ├── data_collection.py        # FastF1 session & weather extraction with caching
│   ├── preprocessing.py          # Pit-lap, Lap 1, non-green-flag & 107% outlier filtering
│   ├── feature_engineering.py    # Leakage-free lag & rolling stint features
│   ├── train.py                  # Group-split model training & comparison
│   ├── predict.py                # Model inference and delta reconstruction
│   └── evaluate.py               # Leave-One-Grand-Prix-Out out-of-sample evaluation
├── tests/
│   └── test_pipeline.py          # Automated data-leakage verification test
└── requirements.txt
```

## Setup & Usage (Linux / macOS)

1. **Clone and switch to the pipeline branch:**
   ```bash
   git clone https://github.com
   cd F1-predictions
   git checkout rebuild/real-f1-data-pipeline
   ```

2. **Create a virtual environment and install dependencies:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Fetch real 2024 F1 race data & build features:**
   ```bash
   python scripts/fetch_data.py
   ```

4. **Train and compare models (unseen circuit split):**
   ```bash
   python src/f1_predictions/train.py
   ```

5. **Run multi-GP out-of-sample evaluation & launch the dashboard:**
   ```bash
   python src/f1_predictions/evaluate.py
   streamlit run app/streamlit_app.py
   ```

## Results (Unseen Test Race: 2024 United States GP — 837 Laps)

| Model | MAE (sec) | RMSE (sec) | R² |
| :--- | :---: | :---: | :---: |
| Naive Baseline (`PrevLap`) | 0.3921 | 0.5827 | 0.7904 |
| Linear Regression (Delta) | 0.3728 | 0.5371 | 0.8219 |
| Gradient Boosting (Delta) | 0.3705 | 0.5271 | 0.8284 |
| **Random Forest (Delta)** | **0.3639** | **0.5196** | **0.8333** |

## Limitations & Scope
- **Timing vs. Telemetry:** Uses lap-level timing splits, tyre stints, and weather logs rather than high-frequency car telemetry (speed/throttle/brake traces).
- **Green-Flag Laps Only:** Pit-in/out laps, Lap 1 standing starts, and Safety Car/VSC laps are excluded to model representative racing pace.
- **Compound Sample Imbalance:** Hard and Medium compounds dominate dry 2024 race stints; rare late-race Soft-tyre stints have higher variance.
- **Not a Race-Winner Predictor:** Models lap-to-lap pace progression rather than full race strategy simulations or overtake probabilities.

*Disclaimer: This is an unofficial educational/portfolio project using publicly accessible FastF1 timing data and is not affiliated with Formula 1 or the FIA.*
