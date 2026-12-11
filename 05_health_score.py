import pandas as pd
import numpy as np
import joblib

ANOMALY_MODEL_PATH = "./model_anomaly_hybrid.joblib"
RUL_MODEL_PATH = "./model_rul_gbm.joblib"
FM_MODEL_PATH = "./model_failure_mode_rf.joblib"

CRITICAL_THRESHOLD = 20.0   # health_score < 20%   -> Critical
WARNING_THRESHOLD = 50.0    # health_score < 50%   -> Warning (>= 20%)
                             # health_score >= 50%  -> Normal

OVERRIDE_P_ANOMALY_THRESHOLD = 0.8

OVERRIDE_SCORE_CAP = 19.5

ISO_SCORE_NORMAL_ANCHOR = 0.474
ISO_SCORE_FAILURE_ANCHOR = 0.625

SENSOR_THRESHOLDS = {
    "vibration_rms_g":       {"elevated": 0.045, "critical": 0.15},
    "vibration_z_g":         {"elevated": 0.044, "critical": 0.12},
    "current_imbalance_pct": {"elevated": 2.0,   "critical": 5.0},
    "temperature_winding_C": {"elevated": 42.0,  "critical": 55.0},
    "audio_level_dB":        {"elevated": 45.0,  "critical": 55.0},
}

FAILURE_MODE_INFO = {
    "bearing_wear": {
        "label": "Bearing Wear",
        "sensor_col": "vibration_rms_g",
        "sensor_label": "vibration RMS",
        "unit": "g",
        "action_elevated": "Schedule a bearing inspection and review the "
                            "vibration trend at the next planned maintenance window.",
        "action_critical": "Schedule immediate bearing lubrication and a full "
                            "vibration spectrum analysis within 24 hours. "
                            "Consider derating or shutdown if the trend continues to rise.",
    },
    "rotor_bar_break": {
        "label": "Rotor Bar Break",
        "sensor_col": "current_imbalance_pct",
        "sensor_label": "current imbalance",
        "unit": "%",
        "action_elevated": "Check phase current balance and schedule a rotor "
                            "bar continuity test at the next opportunity.",
        "action_critical": "Perform an immediate rotor bar continuity / motor "
                            "current signature analysis (MCSA) and restrict load within 24 hours.",
    },
    "stator_insulation_fault": {
        "label": "Stator Insulation Fault",
        "sensor_col": "temperature_winding_C",
        "sensor_label": "winding temperature",
        "unit": "degC",
        "action_elevated": "Schedule an insulation resistance / polarization "
                            "index test and review the cooling system's performance.",
        "action_critical": "Perform an immediate insulation resistance test "
                            "and reduce load within 24 hours to prevent thermal "
                            "runaway of the winding insulation.",
    },
    "shaft_misalignment_unbalance": {
        "label": "Shaft Misalignment / Unbalance",
        "sensor_col": "vibration_rms_g",
        "sensor_label": "vibration RMS",
        "unit": "g",
        "action_elevated": "Schedule a laser shaft alignment check and "
                            "coupling inspection at the next planned stop.",
        "action_critical": "Schedule an immediate laser alignment check and "
                            "coupling/foundation inspection within 24 hours; "
                            "monitor for an accelerating vibration trend.",
    },
}


class HealthScorer:
    """
    Orchestrator class that loads all trained models (A, B, C) once at
    initialization, so it can be reused repeatedly to score many
    rows/machines without reloading models each time (efficient for
    real-time dashboard/API usage).
    """

    def __init__(self):
        anomaly_bundle = joblib.load(ANOMALY_MODEL_PATH)
        rul_bundle = joblib.load(RUL_MODEL_PATH)
        fm_bundle = joblib.load(FM_MODEL_PATH)

        self.rf_model = anomaly_bundle["rf_model"]
        self.iso_model = anomaly_bundle["iso_model"]
        self.scaler = anomaly_bundle["scaler"]
        self.anomaly_cols = anomaly_bundle["feature_cols"]

        self.rul_model = rul_bundle["model"]
        self.rul_cols = rul_bundle["feature_cols"]
        self.rul_fill = rul_bundle.get("fill_values")

        self.fm_model = fm_bundle["model"]
        self.fm_cols = fm_bundle["feature_cols"]
        self.fm_fill = fm_bundle["fill_values"]

        # Training-time medians for the anomaly model. Falls back to 0 only
        # if scoring against an older bundle saved before this fix.
        self.anomaly_fill = anomaly_bundle.get("fill_values")

    def _anomaly_signals(self, x_anom: pd.DataFrame):
        """
        Purpose: compute every anomaly-related signal Model A can produce for
        a single row, keeping the CONTINUOUS hybrid probability separate from
        the DISCRETE Isolation Forest outlier flag, since Stage 3's smart
        override needs both independently (see module docstring, item 2).

        Returns
        -------
        p_anomaly : float in [0, 1]
            Hybrid anomaly probability = max(RF probability, normalized
            Isolation Forest outlier score). Feeds the non-linear base score.
        iso_is_severe_outlier : bool
            True when the Isolation Forest's own hard decision boundary
            (raw predict() label == -1) flags this row as an outlier
            relative to the learned "healthy motor" baseline. This is a
            harder, independent safety net used ONLY by the smart override,
            not blended into the continuous p_anomaly value above.
        """
        p_rf = float(self.rf_model.predict_proba(x_anom)[0, 1])

        x_scaled = self.scaler.transform(x_anom)

        raw_iso_score = -self.iso_model.score_samples(x_scaled)[0]
        iso_score_norm = float(np.clip(
            (raw_iso_score - ISO_SCORE_NORMAL_ANCHOR) / (ISO_SCORE_FAILURE_ANCHOR - ISO_SCORE_NORMAL_ANCHOR),
            0.0, 1.0,
        ))

        iso_is_severe_outlier = bool(self.iso_model.predict(x_scaled)[0] == -1)

        p_anomaly = max(p_rf, float(iso_score_norm))
        return p_anomaly, iso_is_severe_outlier

    @staticmethod
    def _compute_status(health_score: float) -> str:
        if health_score < CRITICAL_THRESHOLD:
            return "Critical"
        if health_score < WARNING_THRESHOLD:
            return "Warning"
        return "Normal"

    @staticmethod
    def _diagnose(row: pd.Series, fm_pred: str, status: str):
        info = FAILURE_MODE_INFO.get(fm_pred)
        if info is None:
            failure_cause = f"Unclassified anomaly pattern (model output: '{fm_pred}')"
            maintenance_action = (
                "Anomaly indication present with no confident failure-mode "
                "match. Manual inspection by a qualified technician is required."
            )
            return failure_cause, maintenance_action

        sensor_col = info["sensor_col"]
        sensor_val = row.get(sensor_col, np.nan)
        thresholds = SENSOR_THRESHOLDS.get(sensor_col, {})
        elevated = thresholds.get("elevated")
        critical = thresholds.get("critical")

        if pd.notna(sensor_val) and elevated is not None and critical is not None:
            severity = "CRITICAL" if sensor_val >= critical else (
                "WARNING" if sensor_val >= elevated else
                ("CRITICAL" if status == "Critical" else "WARNING")
            )
        else:
            severity = "CRITICAL" if status == "Critical" else "WARNING"

        action = info["action_critical"] if severity == "CRITICAL" else info["action_elevated"]

        sensor_val_str = f"{sensor_val:.3f}" if pd.notna(sensor_val) else "N/A"
        failure_cause = f"{info['label']} suspected ({info['sensor_label']} = {sensor_val_str} {info['unit']})"
        maintenance_action = (
            f"{severity}: High {info['sensor_label']} detected ({sensor_val_str} {info['unit']}) "
            f"with suspected {info['label']}. {action}"
        )
        return failure_cause, maintenance_action

    def score_row(self, row: pd.Series) -> dict:
        anom_fill = self.anomaly_fill if self.anomaly_fill is not None else 0
        x_anom = row[self.anomaly_cols].fillna(anom_fill).to_frame().T
        p_anomaly, iso_is_severe_outlier = self._anomaly_signals(x_anom)

        rul_fill = self.rul_fill if self.rul_fill is not None else 0
        x_rul = row[self.rul_cols].fillna(rul_fill).to_frame().T
        predicted_rul_days = round(float(max(self.rul_model.predict(x_rul)[0], 0)), 1)

        base_score = 100.0 * (1.0 - p_anomaly) ** 2

        override_triggered = (p_anomaly > OVERRIDE_P_ANOMALY_THRESHOLD) or iso_is_severe_outlier

        if override_triggered:
            health_score = min(base_score, OVERRIDE_SCORE_CAP)
        else:
            health_score = base_score

        health_score = round(min(max(health_score, 0.0), 100.0), 1)
        status = self._compute_status(health_score)

        failure_cause = "No significant anomaly indication. Motor operating within normal parameters."
        maintenance_action = "Continue routine condition monitoring. No immediate action required."

        if health_score < WARNING_THRESHOLD:
            x_fm = row[self.fm_cols].fillna(self.fm_fill).to_frame().T
            fm_pred = self.fm_model.predict(x_fm)[0]
            failure_cause, maintenance_action = self._diagnose(row, fm_pred, status)

            if override_triggered:
                maintenance_action = (
                    f"AUTOMATIC CRITICAL OVERRIDE ACTIVE (model RUL estimate = "
                    f"{predicted_rul_days} days, disregarded for this score). "
                    f"{maintenance_action}"
                )

        return {
            "machine_id": row.get("machine_id"),
            "health_score": health_score,
            "status": status,
            "predicted_rul_days": predicted_rul_days,
            "failure_cause": failure_cause,
            "maintenance_action": maintenance_action,
        }


import math


def _holt_linear_smoothing(values: np.ndarray, alpha: float = 0.3, beta: float = 0.3):
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 2:
        raise ValueError("Holt's linear smoothing requires at least 2 data points.")

    level = values[0]
    trend = values[1] - values[0]

    one_step_errors = []
    for i in range(1, n):
        forecast_i = level + trend
        one_step_errors.append(values[i] - forecast_i)

        prev_level = level
        level = alpha * values[i] + (1 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1 - beta) * trend

    if len(one_step_errors) > 1:
        resid_std = float(np.std(one_step_errors, ddof=1))
    else:
        resid_std = max(float(np.std(values)) * 0.1, 1e-6)

    return float(level), float(trend), resid_std


def _normal_cdf(x: float, mu: float = 0.0, sigma: float = 1.0) -> float:
    if sigma <= 1e-9:
        return 1.0 if x >= mu else 0.0
    z = (x - mu) / (sigma * math.sqrt(2))
    return 0.5 * (1.0 + math.erf(z))


def aggregate_daily_health_score(history_df: pd.DataFrame) -> pd.Series:
    df = history_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    daily = df.set_index("timestamp")["health_score"].resample("1D").mean().dropna()
    return daily


def forecast_health_score_and_risk(
    history_df: pd.DataFrame,
    horizon_days: int = 7,
    alpha: float = 0.3,
    beta: float = 0.3,
    degradation_threshold: float = WARNING_THRESHOLD,
) -> dict | None:
    daily = aggregate_daily_health_score(history_df)
    if len(daily) < 3:
        return None

    level, trend, resid_std = _holt_linear_smoothing(daily.to_numpy(), alpha=alpha, beta=beta)

    forecast_raw = level + horizon_days * trend
    forecast_score = float(np.clip(forecast_raw, 0.0, 100.0))

    sigma_h = resid_std * math.sqrt(horizon_days)

    prob_degraded = _normal_cdf(degradation_threshold, mu=forecast_raw, sigma=sigma_h)
    prob_degraded = float(np.clip(prob_degraded, 0.0, 1.0))
    prob_normal = 1.0 - prob_degraded

    return {
        "current_health_score": round(float(daily.iloc[-1]), 1),
        "forecast_health_score": round(forecast_score, 1),
        "forecast_horizon_days": horizon_days,
        "trend_per_day": round(trend, 3),
        "prob_degraded_pct": round(prob_degraded * 100, 1),
        "prob_normal_pct": round(prob_normal * 100, 1),
        "resid_std": round(resid_std, 3),
    }


def main():
    df = pd.read_parquet("./features.parquet")
    scorer = HealthScorer()

    latest = df.sort_values("timestamp").groupby("machine_id").tail(1)

    rows = [scorer.score_row(r) for _, r in latest.iterrows()]
    out = pd.DataFrame(rows).sort_values("health_score", ascending=True)

    pd.set_option("display.width", 160)
    pd.set_option("display.max_colwidth", 60)
    print("=== Fleet Health Score Summary (Stage 3: Non-Linear Scoring + Smart Override) ===")
    print(out.to_string(index=False))

    n_critical = int((out["status"] == "Critical").sum())
    n_warning = int((out["status"] == "Warning").sum())
    n_normal = int((out["status"] == "Normal").sum())
    print(f"\nFleet summary: {n_critical} Critical | {n_warning} Warning | {n_normal} Normal "
          f"(total {len(out)} machines)")


if __name__ == "__main__":
    main()
