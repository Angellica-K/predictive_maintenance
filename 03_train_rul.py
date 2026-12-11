import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

FEATURES_PATH = "./features.parquet"
MODEL_OUT = "./model_rul_gbm.joblib"

RUL_BINS = [(-0.01, 3), (3, 10), (10, 30), (30, np.inf)]
RUL_BIN_LABELS = ["0-3 days (critical)", "3-10 days (near failure)",
                   "10-30 days (planning window)", ">30 days (long horizon)"]


def get_feature_cols(df: pd.DataFrame) -> list:
    exclude = {
        "timestamp", "machine_id", "health_status", "failure_mode",
        "RUL_days", "is_censored", "is_anomaly", "operating_hours",
    }
    return [c for c in df.columns if c not in exclude and df[c].dtype != "O"]


def mae_by_rul_bin(y_true: pd.Series, y_pred: np.ndarray) -> pd.DataFrame:
    rows = []
    y_true_arr = y_true.to_numpy()
    for (lo, hi), label in zip(RUL_BINS, RUL_BIN_LABELS):
        mask = (y_true_arr > lo) & (y_true_arr <= hi)
        n = int(mask.sum())
        if n == 0:
            rows.append({"rul_bin": label, "n_samples": 0, "mae_days": np.nan})
            continue
        mae = mean_absolute_error(y_true_arr[mask], y_pred[mask])
        rows.append({"rul_bin": label, "n_samples": n, "mae_days": round(mae, 2)})
    return pd.DataFrame(rows)


def main():
    df = pd.read_parquet(FEATURES_PATH)
    df_rul = df[df["is_censored"] == 0].copy()  

    feat_cols = get_feature_cols(df_rul)

    test_machines = ["MTR-006", "MTR-018", "MTR-002"]
    train = df_rul[~df_rul["machine_id"].isin(test_machines)]
    test = df_rul[df_rul["machine_id"].isin(test_machines)]

    train_ids = set(train["machine_id"].unique())
    test_ids = set(test["machine_id"].unique())
    assert train_ids.isdisjoint(test_ids), (
        f"Data leakage detected: machine_id overlap between train/test: "
        f"{train_ids & test_ids}"
    )

    X_train, y_train = train[feat_cols], train["RUL_days"]
    X_test, y_test = test[feat_cols], test["RUL_days"]

    fill_values = X_train.median()
    X_train = X_train.fillna(fill_values)
    X_test = X_test.fillna(fill_values)

    model = GradientBoostingRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test).clip(min=0)  # RUL can never be negative

    mae = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    print(f"Overall MAE  = {mae:.2f} days")
    print(f"Overall RMSE = {rmse:.2f} days  (n={len(y_test)})")

    bin_table = mae_by_rul_bin(y_test, y_pred)
    print("\n=== MAE breakdown by RUL bin (overall vs near-failure) ===")
    print(bin_table.to_string(index=False))

    near_fail = y_test < 10
    if near_fail.any():
        mae_near = mean_absolute_error(y_test[near_fail], y_pred[near_fail])
        print(f"\nMAE specifically when actual RUL < 10 days = {mae_near:.2f} days "
              f"(n={int(near_fail.sum())})")
        print(f"Comparison -> Overall MAE = {mae:.2f} days | "
              f"Near-failure MAE = {mae_near:.2f} days | "
              f"Delta = {mae_near - mae:+.2f} days")
        if mae_near <= mae:
            print("-> Model is at least as accurate near failure as it is overall. Good sign.")
        else:
            print("-> Model is LESS accurate near failure than overall. "
                  "This is the region that matters most operationally - "
                  "investigate before relying on this model for shutdown decisions.")

    importances = pd.Series(model.feature_importances_, index=feat_cols).sort_values(ascending=False)
    print("\nTop 10 most influential features for RUL prediction:")
    print(importances.head(10))

    joblib.dump({"model": model, "feature_cols": feat_cols, "fill_values": fill_values}, MODEL_OUT)
    print(f"\nModel saved to {MODEL_OUT}")


if __name__ == "__main__":
    main()
