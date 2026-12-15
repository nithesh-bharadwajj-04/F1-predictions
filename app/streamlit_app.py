import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="F1 Lap-Time Prediction", layout="wide")

st.title("🏎️ Formula 1 Lap-Time Prediction Dashboard")
st.markdown(
    "Evaluating a **leakage-free delta-target ML pipeline** across multiple 2024 circuits using "
    "**Leave-One-Grand-Prix-Out** out-of-sample predictions."
)

PREDICTIONS_PATH = Path("data/processed/all_gp_predictions.csv")
METRICS_PATH = Path("models/training_metrics.json")

if not PREDICTIONS_PATH.exists():
    st.error("Missing `data/processed/all_gp_predictions.csv`. Run `python src/f1_predictions/evaluate.py` first.")
    st.stop()

df = pd.read_csv(PREDICTIONS_PATH)

# --- Sidebar / Top Filter: Select Grand Prix ---
gps = sorted(df["GrandPrix"].unique().tolist())
default_gp_idx = gps.index("United States Grand Prix") if "United States Grand Prix" in gps else 0
selected_gp = st.selectbox("Select Grand Prix (Unseen Test Circuit)", gps, index=default_gp_idx)

gp_df = df[df["GrandPrix"] == selected_gp].copy()

# --- Section 1: Circuit Performance KPIs ---
st.header(f"1. Unseen Circuit Performance — {selected_gp}")
baseline_mae = (gp_df["PrevLapTimeSec"] - gp_df["LapTimeSec"]).abs().mean()
model_mae = gp_df["AbsErrorSec"].mean()
model_rmse = (gp_df["ErrorSec"] ** 2).mean() ** 0.5
ss_res = (gp_df["ErrorSec"] ** 2).sum()
ss_tot = ((gp_df["LapTimeSec"] - gp_df["LapTimeSec"].mean()) ** 2).sum()
model_r2 = 1 - (ss_res / ss_tot)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Evaluated Laps", f"{len(gp_df)}")
col2.metric(
    "Model MAE",
    f"{model_mae:.4f} s",
    delta=f"{model_mae - baseline_mae:.4f} s vs Baseline",
    delta_color="inverse",
)
col3.metric("Model RMSE", f"{model_rmse:.4f} s")
col4.metric("R² Score", f"{model_r2:.4f}")

if METRICS_PATH.exists():
    with st.expander("View Model Benchmark Comparison (Linear Regression vs. Random Forest vs. Gradient Boosting)"):
        with open(METRICS_PATH) as f:
            metrics_data = json.load(f)
        st.dataframe(pd.DataFrame(metrics_data["metrics"]).T, use_container_width=True)

# --- Section 2: Driver Lap-by-Lap Comparison ---
st.header("2. Driver Actual vs. Predicted Lap Times")
drivers = sorted(gp_df["Driver"].unique().tolist())
default_drv_idx = drivers.index("LEC") if "LEC" in drivers else 0
selected_driver = st.selectbox("Select Driver", drivers, index=default_drv_idx)

driver_df = gp_df[gp_df["Driver"] == selected_driver].sort_values("LapNumber")
team_name = driver_df["Team"].iloc[0]
driver_mae = driver_df["AbsErrorSec"].mean()

st.caption(f"**Team:** {team_name} | **Driver MAE:** {driver_mae:.4f} s | **Evaluated Laps:** {len(driver_df)}")

fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(driver_df["LapNumber"], driver_df["LapTimeSec"], label="Actual Lap Time (s)", marker="o", linewidth=2)
ax.plot(
    driver_df["LapNumber"],
    driver_df["PredictedLapTimeSec"],
    label="Predicted Lap Time (s)",
    linestyle="--",
    marker="x",
    linewidth=2,
)
ax.set_xlabel("Lap Number")
ax.set_ylabel("Lap Time (seconds)")
ax.set_title(f"{selected_driver} ({team_name}) at {selected_gp} — Actual vs. Predicted Pace")
ax.legend()
ax.grid(True, alpha=0.3)
st.pyplot(fig)

# --- Section 3: Tyre Compound & Error Analysis ---
st.header("3. Tyre Compound & Error Breakdown")
left_col, right_col = st.columns(2)

with left_col:
    st.subheader("MAE by Tyre Compound")
    comp_df = (
        gp_df.groupby("Compound")
        .agg(Laps=("LapTimeSec", "count"), MAE_sec=("AbsErrorSec", "mean"), Bias_sec=("ErrorSec", "mean"))
        .round(4)
    )
    st.dataframe(comp_df, use_container_width=True)

with right_col:
    st.subheader("Prediction Error Distribution")
    fig2, ax2 = plt.subplots(figsize=(6, 3.5))
    ax2.hist(gp_df["ErrorSec"], bins=35, edgecolor="black", alpha=0.75)
    ax2.axvline(0, color="red", linestyle="--", label="Zero Error")
    ax2.set_xlabel("Prediction Error: Predicted - Actual (seconds)")
    ax2.set_ylabel("Lap Count")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    st.pyplot(fig2)

st.markdown("---")
st.caption(
    "Disclaimer: Unofficial personal ML project using FastF1 timing data. "
    "Not affiliated with Formula 1 or the FIA."
)
