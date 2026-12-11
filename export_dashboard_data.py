import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
OUT_PATH = BASE_DIR / "dashboard_data.json"

WARNING_SCORE_THRESHOLD = 50.0
CRITICAL_SCORE_THRESHOLD = 20.0
OVERRIDE_P_ANOMALY_THRESHOLD = 0.8
OVERRIDE_SCORE_CAP = 19.5
ISO_SCORE_NORMAL_ANCHOR = 0.474
ISO_SCORE_FAILURE_ANCHOR = 0.625
PERIODIC_TREND_WINDOW_DAYS = 14
PERIODIC_FORECAST_HORIZON_DAYS = 7

# --------------------------------------------------------------------------
# FALSE-ALARM REDUCTION (Critical status only)
# --------------------------------------------------------------------------
# The raw per-reading health_score already comes from a hybrid model
# (RF probability + IsolationForest severity), but a single 30-minute
# reading can still dip below the Critical threshold from ordinary sensor
# noise or a momentary transient. Two independent layers are applied
# before a machine is allowed to show as "Critical" (and therefore raise a
# loud, siren/notification/popup alarm the operator has to act on):
#
#   1. MULTI-PARAMETER CONFIDENCE - a low health_score alone is not enough.
#      It must also be corroborated by a second, independent signal: either
#      the anomaly-probability model is itself confident (p_anomaly above
#      CRITICAL_CONFIRM_MIN_PANOMALY) or the IsolationForest flagged the
#      reading as a severe outlier (override_triggered). Two different
#      model outputs have to agree, not just one threshold crossing.
#
#   2. CONSECUTIVE-READING PERSISTENCE - even a multi-parameter-validated
#      reading only confirms Critical once CONSECUTIVE_CRITICAL_READINGS
#      readings in a row (no Normal/Warning reading breaking the streak)
#      satisfy it. At the dataset's 30-minute sampling interval this is a
#      ~1.5 hour persistence requirement - enough to filter out single-
#      sample spikes/noise while still catching genuine faults fast.
#
# A reading that trips the raw threshold but fails either check is not
# discarded - it shows as "Warning" (still visible, still tracked) so a
# real, slower-building problem is never hidden; it just isn't allowed to
# trigger the disruptive Critical alarm workflow until confirmed.
# --------------------------------------------------------------------------
CRITICAL_CONFIRM_MIN_PANOMALY = 0.55
CONSECUTIVE_CRITICAL_READINGS = 3

FAILURE_MODE_LABELS = {
    "bearing_wear": "Bearing Wear",
    "rotor_bar_break": "Rotor Bar Break",
    "stator_insulation_fault": "Stator Insulation Fault",
    "shaft_misalignment_unbalance": "Shaft Misalignment / Unbalance",
}

LINE_LAYOUT = {
    "Plant North": {
        "Line N1": ["MTR-001","MTR-002","MTR-003","MTR-004","MTR-005"],
        "Line N2": ["MTR-006","MTR-007","MTR-008","MTR-009","MTR-010"],
        "Line N3": ["MTR-011","MTR-012","MTR-013","MTR-014","MTR-015"]

    },
    "Plant South": {
        "Line S1": ["MTR-016","MTR-017","MTR-018","MTR-019","MTR-020"],
        "Line S2": ["MTR-021","MTR-022","MTR-023","MTR-024","MTR-025"],
        "Line S3": ["MTR-026","MTR-027","MTR-028","MTR-029","MTR-030"],

    },

}
HIERARCHY = {m: {"plant": p, "line": l} for p, lines in LINE_LAYOUT.items() for l, ms in lines.items() for m in ms}


def load_models():
    anomaly_bundle = joblib.load(BASE_DIR / "model_anomaly_hybrid.joblib")
    fm_bundle = joblib.load(BASE_DIR / "model_failure_mode_rf.joblib")
    try:
        rul_bundle = joblib.load(BASE_DIR / "model_rul_gbm.joblib")
        rul_model, rul_cols = rul_bundle["model"], rul_bundle["feature_cols"]
        rul_fill = rul_bundle.get("fill_values")
        print("Loaded model_rul_gbm.joblib successfully.")
    except Exception as exc:  # noqa: BLE001
        print(f"model_rul_gbm.joblib failed to load ({exc}). Retraining a fresh RUL model in-process...")
        rul_model, rul_cols, rul_fill = retrain_rul_model()
    return anomaly_bundle, fm_bundle, rul_model, rul_cols, rul_fill


def retrain_rul_model():
    df = pd.read_parquet(BASE_DIR / "features.parquet")
    df_rul = df[df["is_censored"] == 0].copy()
    exclude = {"timestamp", "machine_id", "health_status", "failure_mode", "RUL_days", "is_censored", "is_anomaly", "operating_hours"}
    feat_cols = [c for c in df_rul.columns if c not in exclude and df_rul[c].dtype != "O"]
    X, y = df_rul[feat_cols], df_rul["RUL_days"]
    fill_values = X.median()
    X = X.fillna(fill_values)
    model = GradientBoostingRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=42)
    model.fit(X, y)
    return model, feat_cols, fill_values


def score_batch(df, anomaly_bundle, fm_bundle, rul_model, rul_cols, rul_fill):
    rf_model, iso_model, scaler = anomaly_bundle["rf_model"], anomaly_bundle["iso_model"], anomaly_bundle["scaler"]
    anomaly_cols = anomaly_bundle["feature_cols"]

    x_anom = df[anomaly_cols].fillna(anomaly_bundle.get("fill_values", 0))
    p_rf = rf_model.predict_proba(x_anom)[:, 1]
    x_scaled = scaler.transform(x_anom)
    raw_iso = -iso_model.score_samples(x_scaled)
    iso_norm = np.clip((raw_iso - ISO_SCORE_NORMAL_ANCHOR) / (ISO_SCORE_FAILURE_ANCHOR - ISO_SCORE_NORMAL_ANCHOR), 0.0, 1.0)
    iso_severe = iso_model.predict(x_scaled) == -1
    p_anomaly = np.maximum(p_rf, iso_norm)

    base_score = 100.0 * (1.0 - p_anomaly) ** 2
    override = (p_anomaly > OVERRIDE_P_ANOMALY_THRESHOLD) | iso_severe
    health_score = np.where(override, np.minimum(base_score, OVERRIDE_SCORE_CAP), base_score)
    health_score = np.clip(health_score, 0.0, 100.0)

    x_rul = df[rul_cols].fillna(rul_fill if rul_fill is not None else 0)
    predicted_rul_days = np.clip(rul_model.predict(x_rul), 0, None)

    fm_model, fm_cols, fm_fill = fm_bundle["model"], fm_bundle["feature_cols"], fm_bundle["fill_values"]
    x_fm = df[fm_cols].fillna(fm_fill)
    fm_pred_all = fm_model.predict(x_fm)

    out = pd.DataFrame({
        "machine_id": df["machine_id"].values,
        "timestamp": pd.to_datetime(df["timestamp"].values),
        "health_score": np.round(health_score, 1),
        "p_anomaly": np.round(p_anomaly, 3),
        "override_triggered": override,
        "predicted_rul_days": np.round(predicted_rul_days, 1),
    }, index=df.index)
    out["failure_mode_pred"] = np.where(out["health_score"] < WARNING_SCORE_THRESHOLD, fm_pred_all, None)
    for col in ["vibration_x_g", "vibration_y_g", "vibration_z_g", "vibration_rms_g",
                "current_R_A", "current_S_A", "current_T_A", "current_avg_A",
                "temperature_winding_C", "temperature_ambient_C", "rpm", "torque_Nm", "audio_level_dB"]:
        if col in df.columns:
            out[col] = df[col].values
    return out


def status_of(score):
    if score >= 75:
        return "Normal"
    if score >= 50:
        return "Warning"
    return "Critical"


def main():
    anomaly_bundle, fm_bundle, rul_model, rul_cols, rul_fill = load_models()

    print("Reading features.parquet...")
    hist = pd.read_parquet(BASE_DIR / "features.parquet")
    hist["timestamp"] = pd.to_datetime(hist["timestamp"])

    print("Scoring full fleet history (vectorized)...")
    scored = score_batch(hist, anomaly_bundle, fm_bundle, rul_model, rul_cols, rul_fill)
    scored["plant"] = scored["machine_id"].map(lambda m: HIERARCHY.get(m, {}).get("plant", "Plant South"))
    scored["line"] = scored["machine_id"].map(lambda m: HIERARCHY.get(m, {}).get("line", "Line S2"))
    scored["raw_status"] = scored["health_score"].apply(status_of)  # instantaneous, single-reading (unfiltered)

    # --- False-alarm reduction: multi-parameter + consecutive-reading confirmation ---
    scored = scored.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)
    scored["critical_candidate"] = (scored["health_score"] < CRITICAL_SCORE_THRESHOLD) & (
        (scored["p_anomaly"] >= CRITICAL_CONFIRM_MIN_PANOMALY) | scored["override_triggered"]
    )

    def _consecutive_confirm_flags(candidate_flags):
        """Given a per-machine, timestamp-ordered boolean array, return a same-length
        boolean array that is True only where CONSECUTIVE_CRITICAL_READINGS
        candidate readings in a row have just been satisfied (streak, not just count)."""
        confirmed = np.zeros(len(candidate_flags), dtype=bool)
        streak = 0
        for i, is_candidate in enumerate(candidate_flags):
            streak = streak + 1 if is_candidate else 0
            confirmed[i] = streak >= CONSECUTIVE_CRITICAL_READINGS
        return confirmed

    confirmed_parts = []
    for mid, g in scored.groupby("machine_id", sort=False):
        flags = _consecutive_confirm_flags(g["critical_candidate"].to_numpy())
        confirmed_parts.append(pd.Series(flags, index=g.index))
    scored["critical_confirmed"] = pd.concat(confirmed_parts).sort_index()

    def _confirmed_status(row):
        if row["critical_confirmed"]:
            return "Critical"
        if row["health_score"] < WARNING_SCORE_THRESHOLD:
            return "Warning"  # demoted from a raw Critical reading until confirmed - still visible, not alarmed
        return "Normal"

    scored["status"] = scored.apply(_confirmed_status, axis=1)

    # ---------------------------------------------------------------
    # 1. FLEET SNAPSHOT (latest reading per machine)
    # ---------------------------------------------------------------
    latest = scored.sort_values("timestamp").groupby("machine_id").tail(1).reset_index(drop=True)
    fleet = []
    for _, r in latest.iterrows():
        fleet.append({
            "id": r["machine_id"], "plant": r["plant"], "line": r["line"],
            "health": round(float(r["health_score"]), 1),
            "rul": round(float(r["predicted_rul_days"]), 1),
            "pAnomaly": round(float(r["p_anomaly"]), 3),
            "override": bool(r["override_triggered"]),
            "failureMode": FAILURE_MODE_LABELS.get(r["failure_mode_pred"], None) if pd.notna(r["failure_mode_pred"]) else None,
            "status": r["status"],
            "rawStatus": r["raw_status"],
            "falseAlarmSuppressed": bool(r["raw_status"] == "Critical" and r["status"] != "Critical"),
            "lastReading": r["timestamp"].strftime("%Y-%m-%d %H:%M"),
        })
    print(f"Fleet snapshot: {len(fleet)} machines")

    # ---------------------------------------------------------------
    # 2. DAILY SERIES (full date range, all machines) - for heatmap,
    #    trend charts, correlation, timeline (all derived client-side)
    # ---------------------------------------------------------------
    scored["date"] = scored["timestamp"].dt.strftime("%Y-%m-%d")
    daily_full = scored.groupby(["machine_id", "date"], as_index=False).agg(
        health=("health_score", "mean"),
        vibration=("vibration_rms_g", "mean"),
        temperature=("temperature_winding_C", "mean"),
        current=("current_avg_A", "mean"),
    )
    daily_full["health"] = daily_full["health"].round(1)
    daily_full["vibration"] = daily_full["vibration"].round(3)
    daily_full["temperature"] = daily_full["temperature"].round(1)
    daily_full["current"] = daily_full["current"].round(2)

    DAILY_WINDOW_DAYS = 45
    daily_series = {}
    kept_dates = set()
    for mid, sub in daily_full.groupby("machine_id"):
        sub = sub.sort_values("date").tail(DAILY_WINDOW_DAYS)
        daily_series[mid] = sub[["date", "health", "vibration", "temperature", "current"]].values.tolist()
        kept_dates.update(sub["date"].tolist())
    all_dates = sorted(kept_dates)
    print(f"Daily series: up to {DAILY_WINDOW_DAYS} days/machine (trailing), {len(daily_series)} machines")

    # ---------------------------------------------------------------
    # 3. HOURLY SERIES (most recent 10 days PER MACHINE - each machine's
    #    own recording window ends at a different date, since most
    #    machines in this dataset stop being recorded once they fail) -
    #    for the Sensor Replay page's detail charts
    # ---------------------------------------------------------------
    hourly_series = {}
    for mid, m_hist in scored.groupby("machine_id"):
        m_cutoff = m_hist["timestamp"].max() - pd.Timedelta(days=1)
        recent = m_hist[m_hist["timestamp"] >= m_cutoff].copy()
        if recent.empty:
            continue
        hourly = recent.set_index("timestamp").resample("1h").mean(numeric_only=True)
        hourly = hourly.drop(columns=["date"], errors="ignore").dropna(subset=["health_score"]).reset_index()
        fm_lookup = recent.set_index(recent["timestamp"].dt.floor("h"))["failure_mode_pred"]

        records = []
        for _, r in hourly.iterrows():
            fm = None
            try:
                val = fm_lookup.loc[r["timestamp"]]
                if isinstance(val, pd.Series):
                    val = val.dropna()
                    val = val.iloc[0] if len(val) else None
                fm = FAILURE_MODE_LABELS.get(val) if pd.notna(val) else None
            except KeyError:
                fm = None
            records.append([
                r["timestamp"].strftime("%m-%d %H:%M"),
                round(float(r["health_score"]), 1),
                round(float(r["p_anomaly"]), 2),
                round(float(r["predicted_rul_days"]), 1),
                fm,
                round(float(r.get("vibration_rms_g", 0)), 3),
                round(float(r.get("current_avg_A", 0)), 2),
                round(float(r.get("temperature_winding_C", 0)), 1),
                round(float(r.get("temperature_ambient_C", 0)), 1),
            ])
        hourly_series[mid] = records
    print(f"Hourly series: last 1 day PER MACHINE, {len(hourly_series)} machines")

    # ---------------------------------------------------------------
    # 4. SENSOR CORRELATION MATRIX
    # ---------------------------------------------------------------
    sensor_cols = ["current_avg_A", "current_imbalance_pct", "voltage_avg_V", "temperature_winding_C",
                   "vibration_x_g", "vibration_y_g", "vibration_z_g", "vibration_rms_g",
                   "rpm", "torque_Nm", "audio_level_dB", "discharge_pressure_bar"]
    corr = hist[sensor_cols].corr().round(2)
    correlation = {"labels": sensor_cols, "matrix": corr.values.tolist()}

    # ---------------------------------------------------------------
    # 5. FEATURE IMPORTANCE (Model A - anomaly RF)
    # ---------------------------------------------------------------
    rf_model = anomaly_bundle["rf_model"]
    importances = pd.Series(rf_model.feature_importances_, index=anomaly_bundle["feature_cols"])
    importances = importances.sort_values(ascending=False).head(10)
    feature_importance = [{"feature": k, "importance": round(float(v), 4)} for k, v in importances.items()]

    # ---------------------------------------------------------------
    # 6. PERIODIC RISK SUMMARY (daily/weekly trend -> risk ranking +
    #    maintenance schedule), same method as periodic_summary.py
    # ---------------------------------------------------------------
    risk_rows = []
    ref_ts = hist["timestamp"].max()

    for mid in sorted(HIERARCHY.keys()):
        m_all = scored[scored["machine_id"] == mid].sort_values("timestamp")
        if m_all.empty:
            continue
        m_ref_ts = m_all["timestamp"].max()  # this machine's OWN most recent reading
        trend_cutoff = m_ref_ts - pd.Timedelta(days=PERIODIC_TREND_WINDOW_DAYS)
        m_scored = m_all[m_all["timestamp"] >= trend_cutoff]
        if m_scored.empty:
            continue
        daily_h = m_scored.set_index("timestamp")["health_score"].resample("1D").mean().dropna()
        if len(daily_h) < 3:
            continue
        values = daily_h.to_numpy(dtype=float)
        level, trend = values[0], values[1] - values[0]
        errors = []
        alpha, beta = 0.3, 0.3
        for i in range(1, len(values)):
            forecast_i = level + trend
            errors.append(values[i] - forecast_i)
            prev_level = level
            level = alpha * values[i] + (1 - alpha) * (level + trend)
            trend = beta * (level - prev_level) + (1 - beta) * trend
        resid_std = float(np.std(errors, ddof=1)) if len(errors) > 1 else max(float(np.std(values)) * 0.1, 1e-6)

        horizon = PERIODIC_FORECAST_HORIZON_DAYS
        forecast_raw = level + horizon * trend
        forecast_score = float(np.clip(forecast_raw, 0, 100))
        sigma_h = resid_std * (horizon ** 0.5)
        from math import erf, sqrt
        z = (WARNING_SCORE_THRESHOLD - forecast_raw) / (sigma_h * sqrt(2)) if sigma_h > 1e-9 else (1 if WARNING_SCORE_THRESHOLD >= forecast_raw else -1) * 999
        prob_degraded = float(np.clip(0.5 * (1 + erf(z)), 0, 1)) * 100

        avg_period = float(daily_h.mean())
        current_score = float(daily_h.iloc[-1])
        trend_dir = "Improving" if trend > 0.3 else ("Degrading" if trend < -0.3 else "Stable")

        days_to_warning = None
        if level > WARNING_SCORE_THRESHOLD and trend < 0:
            days_to_warning = round((WARNING_SCORE_THRESHOLD - level) / trend, 1)
            if days_to_warning > 30:
                days_to_warning = None
        elif level <= WARNING_SCORE_THRESHOLD:
            days_to_warning = 0.0

        below = m_scored[m_scored["health_score"] < WARNING_SCORE_THRESHOLD]
        dominant_mode = None
        if not below.empty:
            counts = below["failure_mode_pred"].value_counts()
            if len(counts):
                dominant_mode = FAILURE_MODE_LABELS.get(counts.index[0], counts.index[0])

        if avg_period < CRITICAL_SCORE_THRESHOLD:
            band, priority, offset = "Critical", "Immediate", 0.0
        elif avg_period < WARNING_SCORE_THRESHOLD:
            band, priority, offset = "Warning", "This Week", 2.0
        elif trend_dir == "Degrading" and days_to_warning is not None:
            band = "Normal"
            priority, offset = ("This Week", max(days_to_warning, 0.5)) if days_to_warning <= 7 else ("This Month", days_to_warning)
        else:
            band, priority, offset = "Normal", "Monitor", 14.0

        needs_action = band in ("Critical", "Warning") or trend_dir == "Degrading"

        if band in ("Critical", "Warning"):
            action = (f"Immediate action - schedule inspection now, suspected {dominant_mode}."
                      if dominant_mode else "Manual inspection required - no confident failure-mode match.")
            summary = (f"{mid} needs maintenance now - in {band} condition over the last "
                       f"{PERIODIC_TREND_WINDOW_DAYS} days (avg {avg_period:.1f}%).")
        elif trend_dir == "Degrading" and days_to_warning is not None:
            action = f"Schedule a preventive inspection within {round(days_to_warning)} days."
            summary = (f"{mid} needs maintenance within {round(days_to_warning)} days - Health Score "
                       f"falling ~{abs(trend):.1f} pts/day (currently {current_score:.1f}%).")
        elif trend_dir == "Degrading":
            action = "Recommend a precautionary inspection this week."
            summary = f"{mid} is trending down - Health Score fell ~{abs(trend):.1f} pts/day."
        elif trend_dir == "Improving":
            action = "No action required. Continue routine monitoring."
            summary = f"{mid} is trending up (+{trend:.1f} pts/day). No action needed."
        else:
            action = "No action required. Continue routine monitoring."
            summary = f"{mid} is stable ({current_score:.1f}%). No action needed."

        risk_rows.append({
            "id": mid, "plant": HIERARCHY[mid]["plant"], "line": HIERARCHY[mid]["line"],
            "current": round(current_score, 1), "avgPeriod": round(avg_period, 1),
            "forecast": round(forecast_score, 1), "trendPerDay": round(trend, 2),
            "trendDirection": trend_dir, "probDegraded": round(prob_degraded, 1),
            "daysToWarning": days_to_warning, "dominantFailureMode": dominant_mode,
            "band": band, "priority": priority, "offsetDays": offset,
            "needsAction": needs_action, "recommendedAction": action, "summary": summary,
            "lastReading": m_ref_ts.strftime("%Y-%m-%d"),
            "_refTs": m_ref_ts,
        })

    risk_rows.sort(key=lambda r: (r["daysToWarning"] if r["daysToWarning"] is not None else 9999, -r["probDegraded"]))
    print(f"Periodic risk summary: {len(risk_rows)} machines")

    maintenance_schedule = [dict(r) for r in risk_rows if r["needsAction"]]
    for r in maintenance_schedule:
        r["scheduledDate"] = (r["_refTs"].normalize() + pd.Timedelta(days=r["offsetDays"])).strftime("%Y-%m-%d")
        r.pop("_refTs", None)
    maintenance_schedule.sort(key=lambda r: r["offsetDays"])
    for r in risk_rows:
        r.pop("_refTs", None)

    # ---------------------------------------------------------------
    # FINAL BUNDLE
    # ---------------------------------------------------------------
    bundle = {
        "meta": {
            "generatedAt": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
            "referenceDate": ref_ts.strftime("%Y-%m-%d"),
            "minDate": all_dates[0], "maxDate": all_dates[-1],
            "trendWindowDays": PERIODIC_TREND_WINDOW_DAYS, "forecastHorizonDays": PERIODIC_FORECAST_HORIZON_DAYS,
        },
        "fleet": fleet,
        "dailySeries": daily_series,
        "allDates": all_dates,
        "hourlySeries": hourly_series,
        "correlation": correlation,
        "featureImportance": feature_importance,
        "riskRanking": risk_rows,
        "maintenanceSchedule": maintenance_schedule,
    }

    with open(OUT_PATH, "w") as f:
        json.dump(bundle, f, separators=(",", ":"))
    size_kb = OUT_PATH.stat().st_size / 1024
    print(f"\nWrote {OUT_PATH} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
