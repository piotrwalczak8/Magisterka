import pandas as pd
import time

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from preprocessing.preprocessing import (
    drop_missing_target,
    fit_preprocessor,
    transform_preprocessor
)

from preprocessing.feature_selection import (
    get_full_feature_set
)

from models.naive_bayes import build_naive_bayes_model
from evaluation.cross_validation import get_cv


# ======================
# KONFIGURACJA
# ======================
TRAIN_PATH = "data/train.csv"
TARGET = "popularity"


print("\n=== NAIVE BAYES EXPERIMENT START ===\n")

# 1. Wczytanie danych
print("[1/6] Loading datasets...")
train_df = pd.read_csv(TRAIN_PATH)

print(f"    Train shape (raw): {train_df.shape}")

# 2. Usunięcie braków w etykiecie
print("\n[2/6] Removing records with missing target...")
train_df = drop_missing_target(train_df, TARGET)

print("\n[3/6] Preparing cross-validation...")

y = train_df[TARGET]

cv = get_cv()

print("    CV: 5-fold StratifiedKFold")
print("    Random state: 42")

print("\n[4/6] Running cross-validation...")

fold_results = []

oof_predictions = pd.Series(
    index=train_df.index,
    dtype="object"
)

for fold, (train_idx, val_idx) in enumerate(
    cv.split(train_df, y),
    start=1
):

    print(f"\n--- Fold {fold}/5 ---")

    fold_start = time.perf_counter()

    train_fold = train_df.iloc[train_idx].copy()
    val_fold = train_df.iloc[val_idx].copy()

    print(f"    Train size: {len(train_fold)}")
    print(f"    Validation size: {len(val_fold)}")

    # --------------------------------------------------------
    # Fit preprocessing ONLY on train fold
    # --------------------------------------------------------

    params = fit_preprocessor(train_fold)

    # --------------------------------------------------------
    # Transform
    # --------------------------------------------------------

    train_processed = transform_preprocessor(
        train_fold,
        params,
        history_df=train_fold
    )

    val_processed = transform_preprocessor(
        val_fold,
        params,
        history_df=train_fold
    )

    # --------------------------------------------------------
    # Feature selection
    # --------------------------------------------------------

    categorical_cols, numerical_cols = get_full_feature_set(
        train_processed
    )

    feature_cols = categorical_cols + numerical_cols

    # --------------------------------------------------------
    # Numerical features sanity check
    # --------------------------------------------------------

    print("\n    Numerical feature statistics:")

    for col in numerical_cols:

        train_series = train_processed[col]
        val_series = val_processed[col]

        print(f"\n      {col}")

        print(
            f"        TRAIN: "
            f"min={train_series.min():.4f}, "
            f"max={train_series.max():.4f}, "
            f"mean={train_series.mean():.4f}, "
            f"median={train_series.median():.4f}, "
            f"negative={(train_series < 0).sum()}, "
            f"zero={(train_series == 0).sum()}"
        )

        print(
            f"        VAL  : "
            f"min={val_series.min():.4f}, "
            f"max={val_series.max():.4f}, "
            f"mean={val_series.mean():.4f}, "
            f"median={val_series.median():.4f}, "
            f"negative={(val_series < 0).sum()}, "
            f"zero={(val_series == 0).sum()}"
        )


    

    X_train = train_processed[feature_cols]
    y_train = train_processed[TARGET]

    X_val = val_processed[feature_cols]
    y_val = val_processed[TARGET]

    print(f"    Number of features: {len(feature_cols)}")

    # --------------------------------------------------------
    # Build model
    # --------------------------------------------------------

    model = build_naive_bayes_model(
        categorical_cols,
        numerical_cols
    )

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    model.fit(X_train, y_train)

    # --------------------------------------------------------
    # Validation prediction
    # --------------------------------------------------------

    y_pred = model.predict(X_val)

    # --------------------------------------------------------
    # Prediction distribution sanity check
    # --------------------------------------------------------

    pred_counts = pd.Series(y_pred).value_counts()

    unpopular_count = pred_counts.get("unpopular", 0)
    popular_count = pred_counts.get("popular", 0)

    total_predictions = len(y_pred)

    print(
        f"    Predicted unpopular: "
        f"{unpopular_count} "
        f"({unpopular_count / total_predictions:.2%})"
    )

    print(
        f"    Predicted popular  : "
        f"{popular_count} "
        f"({popular_count / total_predictions:.2%})"
    )

    actual_counts = y_val.value_counts()

    actual_unpopular = actual_counts.get("unpopular", 0)
    actual_popular = actual_counts.get("popular", 0)

    print(
        f"    Actual unpopular   : "
        f"{actual_unpopular} "
        f"({actual_unpopular / len(y_val):.2%})"
    )

    print(
        f"    Actual popular     : "
        f"{actual_popular} "
        f"({actual_popular / len(y_val):.2%})"
    )

    # --------------------------------------------------------
    # Store OOF predictions
    # --------------------------------------------------------

    oof_predictions.loc[val_fold.index] = y_pred

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_val,
        y_pred
    )

    precision = precision_score(
        y_val,
        y_pred,
        pos_label="popular",
        zero_division=0
    )

    recall = recall_score(
        y_val,
        y_pred,
        pos_label="popular",
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        y_pred,
        pos_label="popular",
        zero_division=0
    )

    fold_results.append({
        "fold": fold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    })

    fold_time = time.perf_counter() - fold_start

    print(f"    Accuracy : {accuracy:.4f}")
    print(f"    Precision: {precision:.4f}")
    print(f"    Recall   : {recall:.4f}")
    print(f"    F1       : {f1:.4f}")
    print(f"    Time     : {fold_time:.4f} seconds")

# ============================================================
# OOF RESULTS
# ============================================================

print("\nOOF prediction coverage:")
print(
    f"    Predictions: "
    f"{oof_predictions.notna().sum()} / {len(oof_predictions)}"
)

valid_oof = oof_predictions.notna()

y_oof = train_df.loc[
    valid_oof,
    TARGET
]

pred_oof = oof_predictions.loc[
    valid_oof
]

cm = confusion_matrix(
    y_oof,
    pred_oof,
    labels=["unpopular", "popular"]
)

print("\nOOF Confusion Matrix:")
print("----------------------------------------")
print("                 Predicted")
print("                 unpopular  popular")
print(
    f"Actual unpopular   {cm[0, 0]:8d}  {cm[0, 1]:7d}"
)
print(
    f"Actual popular     {cm[1, 0]:8d}  {cm[1, 1]:7d}"
)

oof_accuracy = accuracy_score(
    y_oof,
    pred_oof
)

oof_precision = precision_score(
    y_oof,
    pred_oof,
    pos_label="popular",
    zero_division=0
)

oof_recall = recall_score(
    y_oof,
    pred_oof,
    pos_label="popular",
    zero_division=0
)

oof_f1 = f1_score(
    y_oof,
    pred_oof,
    pos_label="popular",
    zero_division=0
)

print("\nOOF metrics:")
print("----------------------------------------")
print(f"Accuracy : {oof_accuracy:.4f}")
print(f"Precision: {oof_precision:.4f}")
print(f"Recall   : {oof_recall:.4f}")
print(f"F1       : {oof_f1:.4f}")

print("\n[5/6] Aggregating cross-validation results...")

results_df = pd.DataFrame(fold_results)

print("\nCross-validation results:")
print("----------------------------------------")

for metric in [
    "accuracy",
    "precision",
    "recall",
    "f1"
]:

    mean = results_df[metric].mean()
    std = results_df[metric].std(ddof=1)

    print(
        f"{metric.capitalize():<10}: "
        f"{mean:.4f} ± {std:.4f}"
    )




print("\n[6/6] Final results...")

print("\n========================================")
print("NAIVE BAYES - 5-FOLD CV")
print("========================================")

for metric in [
    "accuracy",
    "precision",
    "recall",
    "f1"
]:

    mean = results_df[metric].mean()
    std = results_df[metric].std(ddof=1)

    print(
        f"{metric.capitalize():<10}: "
        f"{mean:.4f} ± {std:.4f}"
    )

print("\n=== NAIVE BAYES EXPERIMENT FINISHED ===\n")