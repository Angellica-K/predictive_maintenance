import pandas as pd
import numpy as np
from pathlib import Path

# Resolved relative to this file so the pipeline runs the same way no matter
# who clones the repo or which machine/OS triggers it (previously this was a
# hardcoded Windows path, which broke the pipeline for anyone else).
BASE_DIR = Path(__file__).resolve().parent
RAW_PATH = BASE_DIR / "induction_motor_predictive_maintenance_dummy_data.csv"
OUT_PATH = BASE_DIR / "features.parquet"

SENSOR_COLS = [
    "current_avg_A", "current_imbalance_pct", "voltage_avg_V",
    "temperature_winding_C", "vibration_x_g", "vibration_y_g",
    "vibration_z_g", "vibration_rms_g", "rpm", "torque_Nm",
    "audio_level_dB", "discharge_pressure_bar",
]

SHORT_WIN = 14   
LONG_WIN = 48


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW_PATH, parse_dates=["timestamp"])
    assert df.loc[df["is_censored"] == 1, "RUL_days"].isna().all()
    assert df.loc[df["is_censored"] == 0, "RUL_days"].notna().all()

    df = df.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)
    return df


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("machine_id", group_keys=False)

    for col in SENSOR_COLS:
        df[f"{col}_rmean_s"] = g[col].transform(
            lambda s: s.rolling(SHORT_WIN, min_periods=3).mean())
        df[f"{col}_rstd_s"] = g[col].transform(
            lambda s: s.rolling(SHORT_WIN, min_periods=3).std())
        df[f"{col}_rmean_l"] = g[col].transform(
            lambda s: s.rolling(LONG_WIN, min_periods=5).mean())
        df[f"{col}_roc_l"] = g.apply(
            lambda x: (x[col] - x[col].shift(LONG_WIN)) /
                      x[col].shift(LONG_WIN).replace(0, np.nan)
        ).reset_index(level=0, drop=True)

    return df


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    df["is_anomaly"] = (df["health_status"] != "Normal").astype(int)
    return df


def main():
    df = load_raw()
    df = add_rolling_features(df)
    df = add_labels(df)
    df = df.dropna(subset=[c for c in df.columns if c.endswith("_rmean_l")])
    df.to_parquet(OUT_PATH, index=False)
    print(f"Feature set siap: {df.shape[0]} baris x {df.shape[1]} kolom -> {OUT_PATH}")
    print("Contoh kolom fitur baru:", [c for c in df.columns if "_r" in c][:6])


if __name__ == "__main__":
    main()