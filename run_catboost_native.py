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

from models.catboost_native import (
    build_catboost_native_model
)

from evaluation.cross_validation import (
    get_cv
)


# ============================================================
# Configuration
# ============================================================

TRAIN_PATH = "data/train.csv"
TARGET = "popularity"


# ============================================================
# Experiment start
# ============================================================

print("\n=== CATBOOST NATIVE EXPERIMENT START ===\n")


# ============================================================
# 1. Load dataset
# ============================================================

print("[1/6] Loading dataset...")

train_df = pd.read_csv(TRAIN_PATH)

print(
    f"    Train shape (raw): "
    f"{train_df.shape}"
)


# ============================================================
# 2. Remove records with missing target
# ============================================================

print(
    "\n[2/6] Removing records with missing target..."
)

train_df = drop_missing_target(
    train_df,
    TARGET
)

print(
    f"    Train shape after cleaning target: "
    f"{train_df.shape}"
)


# ============================================================
# 3. Prepare cross-validation
# ============================================================

print(
    "\n[3/6] Preparing cross-validation..."
)

y = train_df[TARGET]

cv = get_cv()

print(
    "    CV: 5-fold StratifiedKFold"
)

print(
    "    Random state: 42"
)


# ============================================================
# 4. Run cross-validation
# ============================================================

print(
    "\n[4/6] Running cross-validation..."
)

fold_results = []

oof_predictions = pd.Series(
    index=train_df.index,
    dtype="object"
)


for fold, (train_idx, val_idx) in enumerate(
    cv.split(train_df, y),
    start=1
):

    print(
        f"\n--- Fold {fold}/5 ---"
    )

    fold_start = time.perf_counter()


    # --------------------------------------------------------
    # Split data
    # --------------------------------------------------------

    train_fold = train_df.iloc[
        train_idx
    ].copy()

    val_fold = train_df.iloc[
        val_idx
    ].copy()


    print(
        f"    Train size: "
        f"{len(train_fold)}"
    )

    print(
        f"    Validation size: "
        f"{len(val_fold)}"
    )


    # --------------------------------------------------------
    # Fit preprocessing ONLY on train fold
    # --------------------------------------------------------

    params = fit_preprocessor(
        train_fold
    )


    # --------------------------------------------------------
    # Transform train and validation
    #
    # Validation history comes exclusively from
    # train_fold. This is important for actor
    # popularity features and leakage prevention.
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

    categorical_cols, numerical_cols = (
        get_full_feature_set(
            train_processed
        )
    )

    feature_cols = (
        categorical_cols +
        numerical_cols
    )


    # --------------------------------------------------------
    # Prepare train / validation data
    # --------------------------------------------------------

    X_train = train_processed[
        feature_cols
    ]

    y_train = train_processed[
        TARGET
    ]

    X_val = val_processed[
        feature_cols
    ]

    y_val = val_processed[
        TARGET
    ]


    print(
        f"    Number of features: "
        f"{len(feature_cols)}"
    )

    print(
        f"    Categorical features: "
        f"{categorical_cols}"
    )

    print(
        f"    Numerical features: "
        f"{numerical_cols}"
    )


    # --------------------------------------------------------
    # Build native CatBoost model
    # --------------------------------------------------------

    model = build_catboost_native_model(
        categorical_cols
    )


    # --------------------------------------------------------
    # Train model
    #
    # CatBoost receives the categorical columns directly.
    # No OneHotEncoder is used.
    # --------------------------------------------------------

    model.fit(
        X_train,
        y_train
    )


    # --------------------------------------------------------
    # Validation prediction
    # --------------------------------------------------------

    y_pred = model.predict(
        X_val
    )


    # CatBoost can return predictions as a
    # one-column array. Convert to a Series/1D array.
    y_pred = y_pred.ravel()


    # --------------------------------------------------------
    # Store OOF predictions
    # --------------------------------------------------------

    oof_predictions.loc[
        val_fold.index
    ] = y_pred


    # --------------------------------------------------------
    # Calculate fold metrics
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


    # --------------------------------------------------------
    # Fold summary
    # --------------------------------------------------------

    fold_time = (
        time.perf_counter() -
        fold_start
    )

    print(
        f"    Accuracy : "
        f"{accuracy:.4f}"
    )

    print(
        f"    Precision: "
        f"{precision:.4f}"
    )

    print(
        f"    Recall   : "
        f"{recall:.4f}"
    )

    print(
        f"    F1       : "
        f"{f1:.4f}"
    )

    print(
        f"    Time     : "
        f"{fold_time:.4f} seconds"
    )


# ============================================================
# OOF prediction coverage
# ============================================================

print(
    "\nOOF prediction coverage:"
)

print(
    f"Predictions: "
    f"{oof_predictions.notna().sum()} / "
    f"{len(oof_predictions)}"
)


# ============================================================
# Prepare OOF data
# ============================================================

valid_oof = (
    oof_predictions.notna()
)

y_oof = train_df.loc[
    valid_oof,
    TARGET
]

pred_oof = oof_predictions.loc[
    valid_oof
]


# ============================================================
# OOF Confusion Matrix
# ============================================================

cm = confusion_matrix(
    y_oof,
    pred_oof,
    labels=[
        "unpopular",
        "popular"
    ]
)


print(
    "\n## OOF Confusion Matrix:\n"
)

print(
    "             Predicted"
)

print(
    "             unpopular  popular"
)

print(
    f"Actual unpopular   "
    f"{cm[0, 0]:6d}    "
    f"{cm[0, 1]:6d}"
)

print(
    f"Actual popular     "
    f"{cm[1, 0]:6d}    "
    f"{cm[1, 1]:6d}"
)


# ============================================================
# OOF Metrics
# ============================================================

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


print(
    "\n## OOF metrics:\n"
)

print(
    f"Accuracy : "
    f"{oof_accuracy:.4f}"
)

print(
    f"Precision: "
    f"{oof_precision:.4f}"
)

print(
    f"Recall   : "
    f"{oof_recall:.4f}"
)

print(
    f"F1       : "
    f"{oof_f1:.4f}"
)


# ============================================================
# 5. Aggregate cross-validation results
# ============================================================

print(
    "\n[5/6] Aggregating cross-validation results..."
)

results_df = pd.DataFrame(
    fold_results
)


print(
    "\n## Cross-validation results:\n"
)


for metric in [
    "accuracy",
    "precision",
    "recall",
    "f1"
]:

    mean = results_df[
        metric
    ].mean()

    std = results_df[
        metric
    ].std(
        ddof=1
    )

    print(
        f"{metric.capitalize():<10}: "
        f"{mean:.4f} ± {std:.4f}"
    )


# ============================================================
# 6. Final results
# ============================================================

print(
    "\n[6/6] Final results...\n"
)

print(
    "=== CATBOOST NATIVE 5-FOLD CV RESULTS ==="
)


for metric in [
    "accuracy",
    "precision",
    "recall",
    "f1"
]:

    mean = results_df[
        metric
    ].mean()

    std = results_df[
        metric
    ].std(
        ddof=1
    )

    print(
        f"{metric.capitalize():<10}: "
        f"{mean:.4f} ± {std:.4f}"
    )


print(
    "\n=== CATBOOST NATIVE EXPERIMENT FINISHED ===\n"
)