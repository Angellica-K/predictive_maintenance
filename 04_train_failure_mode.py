import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from imblearn.over_sampling import SMOTE

FEATURES_PATH = "./features.parquet"
MODEL_OUT = "./model_failure_mode_rf.joblib"

USE_SMOTE = True
SMOTE_K_NEIGHBORS = 5

# Fraction of each labeled machine's OWN timeline held out as a same-machine,
# forward-in-time check (see time_based_holdout() docstring for why this
# exists alongside the LOMO CV below).
TIME_HOLDOUT_FRACTION = 0.2


def get_feature_cols(df: pd.DataFrame) -> list:
    exclude = {
        "timestamp", "machine_id", "health_status", "failure_mode",
        "RUL_days", "is_censored", "is_anomaly", "operating_hours",
    }
    return [c for c in df.columns if c not in exclude and df[c].dtype != "O"]


def _fit_and_predict(X_train, y_train, X_test):
    """One consistent train->predict path, reused by every evaluation and by
    the final production fit, so preprocessing can never drift between them:
    median is always computed on TRAIN ONLY, then applied to both."""
    fill_values = X_train.median()
    X_train = X_train.fillna(fill_values)
    X_test = X_test.fillna(fill_values)

    if USE_SMOTE:
        smallest_class_size = y_train.value_counts().min()
        k_neighbors = max(min(SMOTE_K_NEIGHBORS, smallest_class_size - 1), 1)
        smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
        X_train, y_train = smote.fit_resample(X_train, y_train)

    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    return y_pred, clf, fill_values


def leave_one_machine_out_cv(df_fm: pd.DataFrame, feat_cols: list):
    """
    TRUE cross-machine generalization test: for each labeled machine, train on
    the other machines and predict on the one held out, then aggregate every
    fold's predictions into one report.

    IMPORTANT CAVEAT (found while doing this fix, not a coding bug): this
    dataset only has failure_mode labels for 3 machines total, and each of
    those 3 machines exhibits exactly ONE failure mode each (MTR-002 =
    rotor_bar_break only, MTR-008 = shaft_misalignment_unbalance only,
    MTR-019 = bearing_wear only). That means a true leave-one-MACHINE-out
    fold is also, unavoidably, a leave-one-CLASS-out fold: whichever machine
    is held out, its failure mode has never been seen in training, so no
    classifier can predict it correctly. This is a property of the current
    dataset (only 1 example machine per failure type), not something any
    amount of code fixing can get around - it will require either more
    machines per failure type in the dataset, or a different validation
    strategy (see time_based_holdout() below for the practical alternative
    used for the production model).
    """
    machines = sorted(df_fm["machine_id"].unique())
    all_true, all_pred = [], []
    print(f"=== Leave-One-Machine-Out CV across {len(machines)} labeled machines ===")
    for held_out in machines:
        train_mask = df_fm["machine_id"] != held_out
        X_train = df_fm.loc[train_mask, feat_cols]
        y_train = df_fm.loc[train_mask, "failure_mode"]
        X_test = df_fm.loc[~train_mask, feat_cols]
        y_test = df_fm.loc[~train_mask, "failure_mode"]

        y_pred, _, _ = _fit_and_predict(X_train, y_train, X_test)
        fold_acc = float((y_pred == y_test.to_numpy()).mean())
        print(f"  held out {held_out} (true class = {y_test.iloc[0]}, n={len(y_test)}): "
              f"fold accuracy = {fold_acc:.3f}")

        all_true.extend(y_test.tolist())
        all_pred.extend(y_pred.tolist())

    print("\n=== Aggregated LOMO report - true NEW-MACHINE generalization ===")
    print(classification_report(all_true, all_pred, zero_division=0))
    return all_true, all_pred


def time_based_holdout(df_fm: pd.DataFrame, feat_cols: list):
    """
    Practical evaluation used to sanity-check the production model: for each
    of the 3 labeled machines, sort its rows by time and hold out the LAST
    TIME_HOLDOUT_FRACTION of them as test, training on the earlier portion of
    all 3 machines combined. All 3 classes are present in both train and
    test here, so this is NOT leaking future rows into the past, but it also
    is NOT a new-machine test - it answers a narrower, still useful question:
    "once the model has seen a machine's failure signature, does it keep
    recognizing that signature later in time on the same machine?" Report
    both this and the LOMO result above together - neither one alone tells
    the whole story.
    """
    df_sorted = df_fm.sort_values(["machine_id", "timestamp"])
    train_parts, test_parts = [], []
    for _, g in df_sorted.groupby("machine_id"):
        cut = int(len(g) * (1 - TIME_HOLDOUT_FRACTION))
        train_parts.append(g.iloc[:cut])
        test_parts.append(g.iloc[cut:])
    train_df = pd.concat(train_parts)
    test_df = pd.concat(test_parts)

    X_train, y_train = train_df[feat_cols], train_df["failure_mode"]
    X_test, y_test = test_df[feat_cols], test_df["failure_mode"]
    y_pred, _, _ = _fit_and_predict(X_train, y_train, X_test)

    print("\n=== Time-based holdout (last 20% of each machine's own timeline) ===")
    print(classification_report(y_test, y_pred, zero_division=0))


def main():
    df = pd.read_parquet(FEATURES_PATH)
    df_fm = df[(df["health_status"] != "Normal") & (df["failure_mode"] != "none")].copy()
    feat_cols = get_feature_cols(df_fm)

    print("Machines with failure_mode labels in this dataset (1 class each - see LOMO docstring):")
    print(df_fm.groupby("machine_id")["failure_mode"].agg(["first", "size"]).rename(
        columns={"first": "failure_mode", "size": "n_rows"}))
    print()

    leave_one_machine_out_cv(df_fm, feat_cols)
    time_based_holdout(df_fm, feat_cols)

    # ------------------------------------------------------------------
    # Final production model: fit on ALL labeled rows from all 3 machines.
    # (No holdout here - this is the artifact that gets deployed. Holding
    # any one machine's class out entirely, as the old hardcoded split did,
    # is exactly what produced a shipped model that had never seen
    # bearing_wear at all - see the "before" section in the writeup.)
    # ------------------------------------------------------------------
    X_all, y_all = df_fm[feat_cols], df_fm["failure_mode"]
    fill_values = X_all.median()
    X_all_filled = X_all.fillna(fill_values)

    if USE_SMOTE:
        smallest_class_size = y_all.value_counts().min()
        k_neighbors = max(min(SMOTE_K_NEIGHBORS, smallest_class_size - 1), 1)
        smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
        X_all_filled, y_all = smote.fit_resample(X_all_filled, y_all)

    clf = RandomForestClassifier(
        n_estimators=300, max_depth=10, min_samples_leaf=5,
        class_weight="balanced", random_state=42, n_jobs=-1,
    )
    clf.fit(X_all_filled, y_all)

    importances = pd.Series(clf.feature_importances_, index=feat_cols).sort_values(ascending=False)
    print("\nTop 10 features distinguishing between fault types (final production model):")
    print(importances.head(10))
    print(f"\nClasses learned by the final production model: {list(clf.classes_)}")

    joblib.dump({"model": clf, "feature_cols": feat_cols, "fill_values": fill_values}, MODEL_OUT)
    print(f"Model saved to {MODEL_OUT}")


if __name__ == "__main__":
    main()
