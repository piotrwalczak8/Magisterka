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

from models.decision_tree import build_decision_tree_model
from evaluation.cross_validation import get_cv

# Konfiguracja
TRAIN_PATH = "data/train.csv"
TARGET = "popularity"


print("\n=== DECISION TREE EXPERIMENT START ===\n")

# 1. Wczytanie danych
print("[1/7] Loading datasets...")
train_df = pd.read_csv(TRAIN_PATH)

print(f"    Train shape (raw): {train_df.shape}")

# 2. Usunięcie braków etykiety
print("\n[2/7] Removing records with missing target...")
train_df = drop_missing_target(train_df, TARGET)
print(f"    Train shape after cleaning target: {train_df.shape}")

# 3. Cross-validation
print("\n[3/6] Preparing cross-validation...")

y = train_df[TARGET]

cv = get_cv()

print("    CV: 5-fold StratifiedKFold")
print("    Random state: 42")


# 4. Cross-validation loop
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

    # --------------------------------------------------------
    # Raw train / validation split
    # --------------------------------------------------------

    train_fold = train_df.iloc[train_idx].copy()
    val_fold = train_df.iloc[val_idx].copy()

    print(f"    Train size: {len(train_fold)}")
    print(f"    Validation size: {len(val_fold)}")

    # --------------------------------------------------------
    # Fit preprocessing ONLY on train fold
    # --------------------------------------------------------

    params = fit_preprocessor(train_fold)

    # --------------------------------------------------------
    # Transform train and validation
    #
    # IMPORTANT:
    # history_df is ALWAYS train_fold.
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

    X_train = train_processed[feature_cols]
    y_train = train_processed[TARGET]

    X_val = val_processed[feature_cols]
    y_val = val_processed[TARGET]

    print(f"    Number of features: {len(feature_cols)}")
    print("Categorical features:", categorical_cols)
    print("Numerical features:", numerical_cols)

    # --------------------------------------------------------
    # Build model
    # --------------------------------------------------------

    model = build_decision_tree_model(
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

# ------------------------------------------------------------
# OOF Confusion Matrix
# ------------------------------------------------------------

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

# ------------------------------------------------------------
# OOF Metrics
# ------------------------------------------------------------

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

# 5. Aggregate results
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


# 6. Final summary
print("\n[6/6] Final results...")

print("\n========================================")
print("DECISION TREE - 5-FOLD CV")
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

print("\n=== DECISION TREE EXPERIMENT FINISHED ===\n")