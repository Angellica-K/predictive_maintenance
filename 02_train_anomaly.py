import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, precision_recall_fscore_support

FEATURES_PATH = "./features.parquet"
MODEL_OUT = "./model_anomaly_hybrid.joblib"

ISO_CONTAMINATION = 0.02


def get_feature_cols(df: pd.DataFrame) -> list:
    exclude = {
        "timestamp", "machine_id", "health_status", "failure_mode",
        "RUL_days", "is_censored", "is_anomaly", "operating_hours",
    }
    return [c for c in df.columns if c not in exclude and df[c].dtype != "O"]


def split_by_machine(df: pd.DataFrame, test_machines: list):
    train = df[~df["machine_id"].isin(test_machines)].copy()
    test = df[df["machine_id"].isin(test_machines)].copy()
    return train, test


def lead_time_eval(df_test: pd.DataFrame, y_pred: np.ndarray, pred_col_name: str = "pred"):
    df_test = df_test.copy()
    df_test[pred_col_name] = y_pred
    results = []
    for mid, g in df_test.groupby("machine_id"):
        g = g.sort_values("timestamp")
        crit_rows = g[g["health_status"].isin(["Critical", "Failure"])]
        if crit_rows.empty:
            continue
        t_critical = crit_rows["timestamp"].iloc[0]
        alarm_rows = g[(g[pred_col_name] == 1) & (g["timestamp"] < t_critical)]
        if alarm_rows.empty:
            continue
        t_alarm = alarm_rows["timestamp"].iloc[0]
        lead_hours = (t_critical - t_alarm).total_seconds() / 3600
        results.append({"machine_id": mid, "lead_time_hours": lead_hours})
    return pd.DataFrame(results)


class HybridAnomalyDetector:
    def __init__(self, rf: RandomForestClassifier, iso: IsolationForest,
                 scaler: StandardScaler, feature_cols: list):
        self.rf = rf
        self.iso = iso
        self.scaler = scaler
        self.feature_cols = feature_cols

    def predict_components(self, X: pd.DataFrame):
        rf_pred = self.rf.predict(X[self.feature_cols])

        X_scaled = self.scaler.transform(X[self.feature_cols])
        iso_raw = self.iso.predict(X_scaled)
        iso_outlier = (iso_raw == -1).astype(int)

        hybrid_pred = np.maximum(rf_pred, iso_outlier)
        return rf_pred, iso_outlier, hybrid_pred

    def anomaly_score(self, X: pd.DataFrame):
        p_rf = self.rf.predict_proba(X[self.feature_cols])[:, 1]
        X_scaled = self.scaler.transform(X[self.feature_cols])
        raw_iso_score = -self.iso.score_samples(X_scaled)
        iso_score_norm = 1 / (1 + np.exp(-(raw_iso_score - (-self.iso.offset_)) * 10))
        return np.maximum(p_rf, iso_score_norm)


def main():
    df = pd.read_parquet(FEATURES_PATH)
    feat_cols = get_feature_cols(df)
    test_machines = ["MTR-006", "MTR-008", "MTR-007", "MTR-004"]
    train, test = split_by_machine(df, test_machines)

    X_train, y_train = train[feat_cols], train["is_anomaly"]
    X_test, y_test = test[feat_cols], test["is_anomaly"]

    fill_values = X_train.median()
    X_train = X_train.fillna(fill_values)
    X_test = X_test.fillna(fill_values)

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    X_train_normal = X_train[y_train == 0]

    scaler = StandardScaler().fit(X_train_normal)
    X_train_normal_scaled = scaler.transform(X_train_normal)

    iso = IsolationForest(
        n_estimators=300,
        contamination=ISO_CONTAMINATION,
        random_state=42,
        n_jobs=-1,
    )
    iso.fit(X_train_normal_scaled)

    hybrid = HybridAnomalyDetector(rf=rf, iso=iso, scaler=scaler, feature_cols=feat_cols)

    # ---------------------------------------------------------------------
    # Evaluation: RF-only vs Isolation-Forest-only vs Hybrid (combined)
    # ---------------------------------------------------------------------
    rf_pred, iso_outlier, hybrid_pred = hybrid.predict_components(X_test)

    print("=== [1/3] Random Forest ONLY ===")
    print(classification_report(y_test, rf_pred, target_names=["Normal", "Anomaly"]))

    print("=== [2/3] Isolation Forest ONLY (novelty detector, unsupervised) ===")
    print(classification_report(y_test, iso_outlier, target_names=["Normal", "Anomaly"]))

    print("=== [3/3] HYBRID (RF OR Isolation Forest) - final production logic ===")
    print(classification_report(y_test, hybrid_pred, target_names=["Normal", "Anomaly"]))

    prec, rec, f1, _ = precision_recall_fscore_support(y_test, hybrid_pred, average="binary")
    print(f"Hybrid -> Precision={prec:.3f}  Recall={rec:.3f}  F1={f1:.3f}")

    prec_rf, rec_rf, f1_rf, _ = precision_recall_fscore_support(y_test, rf_pred, average="binary")
    print(f"RF-only -> Precision={prec_rf:.3f}  Recall={rec_rf:.3f}  F1={f1_rf:.3f}")
    print(f"Delta recall from adding Isolation Forest: {rec - rec_rf:+.3f}")

    lt_rf = lead_time_eval(test, rf_pred, pred_col_name="pred_rf")
    lt_hybrid = lead_time_eval(test, hybrid_pred, pred_col_name="pred_hybrid")
    if not lt_hybrid.empty:
        print("\n=== Lead time (hours) - RF-only ===")
        print(lt_rf)
        print(f"Average lead time (RF-only): {lt_rf['lead_time_hours'].mean():.1f} hours")
        print("\n=== Lead time (hours) - Hybrid ===")
        print(lt_hybrid)
        print(f"Average lead time (Hybrid): {lt_hybrid['lead_time_hours'].mean():.1f} hours")

    importances = pd.Series(rf.feature_importances_, index=feat_cols).sort_values(ascending=False)
    print("\nTop 10 most important features (Random Forest component):")
    print(importances.head(10))

    joblib.dump(
        {
            "rf_model": rf,
            "iso_model": iso,
            "scaler": scaler,
            "feature_cols": feat_cols,
            "fill_values": fill_values,  # training-time median, reused at inference (no fillna(0) mismatch)
        },
        MODEL_OUT,
    )
    print(f"\nModel bundle saved to {MODEL_OUT}")


if __name__ == "__main__":
    main()
