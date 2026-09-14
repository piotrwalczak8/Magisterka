import pandas as pd
import numpy as np
import time

from sklearn.model_selection import StratifiedKFold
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

from models.neural_network import (
    build_neural_network_model
)


# ============================================================
# CONFIGURATION
# ============================================================

TRAIN_PATH = "data/train.csv"

TARGET = "popularity"

RANDOM_STATE = 42
N_SPLITS = 5


# ============================================================
# START
# ============================================================

print("\n=== NEURAL NETWORK EXPERIMENT START ===\n")


# ============================================================
# 1. LOAD DATA
# ============================================================

print("[1/6] Loading dataset...")

train_df = pd.read_csv(TRAIN_PATH)

print(f"Train shape (raw): {train_df.shape}")


# ============================================================
# 2. CLEAN TARGET
# ============================================================

print("\n[2/6] Removing records with missing target...")

train_df = drop_missing_target(
    train_df,
    TARGET
)

print(
    f"Train shape after cleaning target: "
    f"{train_df.shape}"
)


# ============================================================
# TARGET
# ============================================================

y = train_df[TARGET].map({
    "unpopular": 0,
    "popular": 1
})

if y.isna().any():
    raise ValueError(
        "Target contains values other than "
        "'unpopular' and 'popular'."
    )

y = y.astype(int)


# ============================================================
# RAW FEATURES
# ============================================================

X_raw = train_df.drop(
    columns=[TARGET]
).copy()


# ============================================================
# 3. CROSS-VALIDATION SETUP
# ============================================================

print("\n[3/6] Preparing cross-validation...")

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

print(
    f"CV: {N_SPLITS}-fold StratifiedKFold"
)

print(
    f"Random state: {RANDOM_STATE}"
)


# ============================================================
# RESULT STORAGE
# ============================================================

fold_accuracy = []
fold_precision = []
fold_recall = []
fold_f1 = []

# OOF predictions
oof_predictions = np.full(
    len(train_df),
    -1,
    dtype=int
)


# ============================================================
# 4. RUN CROSS-VALIDATION
# ============================================================

print("\n[4/6] Running cross-validation...")


for fold, (train_idx, val_idx) in enumerate(
    cv.split(X_raw, y),
    start=1
):

    print(
        f"\n--- Fold {fold}/{N_SPLITS} ---"
    )

    # --------------------------------------------------------
    # RAW TRAIN / VALIDATION DATA
    # --------------------------------------------------------

    train_raw = X_raw.iloc[
        train_idx
    ].copy()

    val_raw = X_raw.iloc[
        val_idx
    ].copy()

    y_train = y.iloc[
        train_idx
    ].copy()

    y_val = y.iloc[
        val_idx
    ].copy()


    # --------------------------------------------------------
    # HISTORY DATA FOR ACTOR POPULARITY
    # --------------------------------------------------------
    #
    # History MUST contain the target column "popularity".
    # It contains ONLY observations from the training fold.
    #
    # This prevents validation-fold information from leaking
    # into the historical actor popularity features.
    # --------------------------------------------------------

    history_train = train_df.iloc[
        train_idx
    ].copy()

    print(
        f"Train size: {len(train_raw)}"
    )

    print(
        f"Validation size: {len(val_raw)}"
    )


    # --------------------------------------------------------
    # FOLD-SPECIFIC PREPROCESSING
    # --------------------------------------------------------
    #
    # Wszystkie parametry zależne od danych są wyznaczane
    # WYŁĄCZNIE na train foldzie:
    #
    # - mediana roku
    # - TOP 50 kategorii
    # - TOP 50 aktorów
    #
    # Następnie te same parametry są stosowane do validation.
    # --------------------------------------------------------

    preprocessing_params = fit_preprocessor(
        train_raw
    )


    # --------------------------------------------------------
    # TRANSFORM TRAIN
    # --------------------------------------------------------

    train_processed = transform_preprocessor(
    train_raw,
    preprocessing_params,
    history_df=history_train
    )


    # --------------------------------------------------------
    # TRANSFORM VALIDATION
    # --------------------------------------------------------

    val_processed = transform_preprocessor(
    val_raw,
    preprocessing_params,
    history_df=history_train
    )


    # --------------------------------------------------------
    # FEATURE SELECTION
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


    print(
        f"Number of features before "
        f"One-Hot Encoding: {len(feature_cols)}"
    )

    print(
        f"Categorical features: "
        f"{categorical_cols}"
    )

    print(
        f"Numerical features: "
        f"{numerical_cols}"
    )


    # --------------------------------------------------------
    # CREATE TRAIN / VALIDATION MATRICES
    # --------------------------------------------------------

    X_train = train_processed[
        feature_cols
    ].copy()

    X_val = val_processed[
        feature_cols
    ].copy()


    # --------------------------------------------------------
    # BUILD NEW MODEL FOR EVERY FOLD
    # --------------------------------------------------------

    model = build_neural_network_model(
        categorical_cols,
        numerical_cols
    )


    # --------------------------------------------------------
    # TRAIN + PREDICT
    # --------------------------------------------------------

    start_time = time.perf_counter()


    model.fit(
        X_train,
        y_train
    )


    y_pred = model.predict(
        X_val
    )


    end_time = time.perf_counter()

    elapsed_time = (
        end_time - start_time
    )


    # --------------------------------------------------------
    # OOF PREDICTIONS
    # --------------------------------------------------------

    oof_predictions[
        val_idx
    ] = y_pred


    # --------------------------------------------------------
    # NUMBER OF FEATURES AFTER OHE
    # --------------------------------------------------------

    preprocessor = (
        model.named_steps[
            "preprocess"
        ]
    )

    transformed_train = (
        preprocessor.transform(
            X_train
        )
    )

    print(
        f"Number of features after "
        f"One-Hot Encoding: "
        f"{transformed_train.shape[1]}"
    )


    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_val,
        y_pred
    )

    precision = precision_score(
        y_val,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        y_pred,
        zero_division=0
    )


    # --------------------------------------------------------
    # STORE RESULTS
    # --------------------------------------------------------

    fold_accuracy.append(
        accuracy
    )

    fold_precision.append(
        precision
    )

    fold_recall.append(
        recall
    )

    fold_f1.append(
        f1
    )


    # --------------------------------------------------------
    # PRINT FOLD RESULTS
    # --------------------------------------------------------

    print(
        f"Accuracy : {accuracy:.4f}"
    )

    print(
        f"Precision: {precision:.4f}"
    )

    print(
        f"Recall   : {recall:.4f}"
    )

    print(
        f"F1       : {f1:.4f}"
    )

    print(
        f"Time     : {elapsed_time:.4f} seconds"
    )


# ============================================================
# OOF PREDICTION COVERAGE
# ============================================================

print("\nOOF prediction coverage:")

oof_count = np.sum(
    oof_predictions != -1
)

print(
    f"Predictions: "
    f"{oof_count} / {len(train_df)}"
)


if oof_count != len(train_df):

    raise RuntimeError(
        "OOF predictions do not cover "
        "the entire dataset."
    )


# ============================================================
# OOF CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y,
    oof_predictions,
    labels=[0, 1]
)


print("\n## OOF Confusion Matrix:\n")

print(
    "             Predicted"
)

print(
    "             unpopular  popular"
)

print(
    f"Actual unpopular "
    f"      {cm[0, 0]:6d}    {cm[0, 1]:6d}"
)

print(
    f"Actual popular "
    f"        {cm[1, 0]:6d}    {cm[1, 1]:6d}"
)


# ============================================================
# OOF METRICS
# ============================================================

oof_accuracy = accuracy_score(
    y,
    oof_predictions
)

oof_precision = precision_score(
    y,
    oof_predictions,
    zero_division=0
)

oof_recall = recall_score(
    y,
    oof_predictions,
    zero_division=0
)

oof_f1 = f1_score(
    y,
    oof_predictions,
    zero_division=0
)


print("\n## OOF metrics:\n")

print(
    f"Accuracy : {oof_accuracy:.4f}"
)

print(
    f"Precision: {oof_precision:.4f}"
)

print(
    f"Recall   : {oof_recall:.4f}"
)

print(
    f"F1       : {oof_f1:.4f}"
)


# ============================================================
# 5. AGGREGATE CROSS-VALIDATION RESULTS
# ============================================================

print(
    "\n[5/6] Aggregating cross-validation results..."
)


accuracy_mean = np.mean(
    fold_accuracy
)

accuracy_std = np.std(
    fold_accuracy,
    ddof=1
)


precision_mean = np.mean(
    fold_precision
)

precision_std = np.std(
    fold_precision,
    ddof=1
)


recall_mean = np.mean(
    fold_recall
)

recall_std = np.std(
    fold_recall,
    ddof=1
)


f1_mean = np.mean(
    fold_f1
)

f1_std = np.std(
    fold_f1,
    ddof=1
)


# ============================================================
# CROSS-VALIDATION RESULTS
# ============================================================

print(
    "\n## Cross-validation results:\n"
)

print(
    f"Accuracy  : "
    f"{accuracy_mean:.4f} ± "
    f"{accuracy_std:.4f}"
)

print(
    f"Precision : "
    f"{precision_mean:.4f} ± "
    f"{precision_std:.4f}"
)

print(
    f"Recall    : "
    f"{recall_mean:.4f} ± "
    f"{recall_std:.4f}"
)

print(
    f"F1        : "
    f"{f1_mean:.4f} ± "
    f"{f1_std:.4f}"
)


# ============================================================
# 6. FINAL RESULTS
# ============================================================

print(
    "\n[6/6] Final results..."
)

print(
    "\n=== NEURAL NETWORK 5-FOLD CV RESULTS ==="
)

print(
    f"Accuracy  : "
    f"{accuracy_mean:.4f} ± "
    f"{accuracy_std:.4f}"
)

print(
    f"Precision : "
    f"{precision_mean:.4f} ± "
    f"{precision_std:.4f}"
)

print(
    f"Recall    : "
    f"{recall_mean:.4f} ± "
    f"{recall_std:.4f}"
)

print(
    f"F1        : "
    f"{f1_mean:.4f} ± "
    f"{f1_std:.4f}"
)

print(
    "\n=== NEURAL NETWORK EXPERIMENT FINISHED ===\n"
)