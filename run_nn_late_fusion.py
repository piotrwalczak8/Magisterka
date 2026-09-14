import time
import random

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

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

from embeddings.text_builder import (
    build_description_text,
    build_metadata_text
)

from embeddings.embedder import embed_texts

from models.neural_network_late_fusion import (
    build_nn_late_fusion_model
)


# ============================================================
# CONFIGURATION
# ============================================================

TRAIN_PATH = "data/train.csv"
TARGET = "popularity"

RANDOM_STATE = 42
N_SPLITS = 5

INNER_VALIDATION_SIZE = 0.10

EPOCHS = 100
BATCH_SIZE = 512

# Budget is deliberately excluded from the experiments.
EXCLUDED_FEATURES = {
    "budget_num"
}


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

tf.keras.utils.set_random_seed(
    RANDOM_STATE
)


# ============================================================
# HELPER: PREPARE TABULAR DATA
# ============================================================

def prepare_tabular_data(
    train_processed,
    validation_processed
):
    """
    Prepare feature-engineered tabular data.

    All preprocessing objects are fitted ONLY on train_processed
    and then applied to validation_processed.

    Returns:
        X_train
        X_validation
        feature_cols
        categorical_cols
        numerical_cols
    """

    # --------------------------------------------------------
    # FEATURE SELECTION
    # --------------------------------------------------------

    categorical_cols, numerical_cols = get_full_feature_set(
        train_processed
    )

    # --------------------------------------------------------
    # EXCLUDE BUDGET
    # --------------------------------------------------------

    categorical_cols = [
        col
        for col in categorical_cols
        if col not in EXCLUDED_FEATURES
    ]

    numerical_cols = [
        col
        for col in numerical_cols
        if col not in EXCLUDED_FEATURES
    ]

    feature_cols = (
        categorical_cols +
        numerical_cols
    )

    # --------------------------------------------------------
    # RAW TABULAR DATA
    # --------------------------------------------------------

    X_train_raw = train_processed[
        feature_cols
    ].copy()

    X_validation_raw = validation_processed[
        feature_cols
    ].copy()

    # ========================================================
    # CATEGORICAL FEATURES
    # ========================================================

    if categorical_cols:

        X_cat_train = (
            X_train_raw[categorical_cols]
            .fillna("unknown")
            .astype(str)
        )

        X_cat_validation = (
            X_validation_raw[categorical_cols]
            .fillna("unknown")
            .astype(str)
        )

        cat_encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )

        X_cat_train = cat_encoder.fit_transform(
            X_cat_train
        )

        X_cat_validation = cat_encoder.transform(
            X_cat_validation
        )

    else:

        X_cat_train = np.empty(
            (len(X_train_raw), 0)
        )

        X_cat_validation = np.empty(
            (len(X_validation_raw), 0)
        )

    # ========================================================
    # NUMERICAL FEATURES
    # ========================================================

    if numerical_cols:

        X_num_train = X_train_raw[
            numerical_cols
        ].apply(
            pd.to_numeric,
            errors="coerce"
        )

        X_num_validation = X_validation_raw[
            numerical_cols
        ].apply(
            pd.to_numeric,
            errors="coerce"
        )

        # ----------------------------------------------------
        # IMPUTATION
        # ----------------------------------------------------

        num_imputer = SimpleImputer(
            strategy="median"
        )

        X_num_train = num_imputer.fit_transform(
            X_num_train
        )

        X_num_validation = num_imputer.transform(
            X_num_validation
        )

        # ----------------------------------------------------
        # SCALING
        # ----------------------------------------------------

        num_scaler = StandardScaler()

        X_num_train = num_scaler.fit_transform(
            X_num_train
        )

        X_num_validation = num_scaler.transform(
            X_num_validation
        )

    else:

        X_num_train = np.empty(
            (len(X_train_raw), 0)
        )

        X_num_validation = np.empty(
            (len(X_validation_raw), 0)
        )

    # ========================================================
    # FINAL TABULAR REPRESENTATION
    # ========================================================

    X_train = np.hstack([
        X_cat_train,
        X_num_train
    ])

    X_validation = np.hstack([
        X_cat_validation,
        X_num_validation
    ])

    return (
        X_train,
        X_validation,
        feature_cols,
        categorical_cols,
        numerical_cols
    )


# ============================================================
# HELPER: PREPARE SBERT REPRESENTATIONS
# ============================================================

def prepare_embedding_data(
    X_description,
    X_metadata,
    train_indices,
    validation_indices
):
    """
    Prepare SBERT embeddings for a train/validation split.

    StandardScaler objects are fitted ONLY on the training
    portion and then applied to validation.
    """

    # --------------------------------------------------------
    # DESCRIPTION
    # --------------------------------------------------------

    X_description_train_raw = (
        X_description[train_indices]
    )

    X_description_validation_raw = (
        X_description[validation_indices]
    )

    description_scaler = StandardScaler()

    X_description_train = (
        description_scaler.fit_transform(
            X_description_train_raw
        )
    )

    X_description_validation = (
        description_scaler.transform(
            X_description_validation_raw
        )
    )

    # --------------------------------------------------------
    # METADATA
    # --------------------------------------------------------

    X_metadata_train_raw = (
        X_metadata[train_indices]
    )

    X_metadata_validation_raw = (
        X_metadata[validation_indices]
    )

    metadata_scaler = StandardScaler()

    X_metadata_train = (
        metadata_scaler.fit_transform(
            X_metadata_train_raw
        )
    )

    X_metadata_validation = (
        metadata_scaler.transform(
            X_metadata_validation_raw
        )
    )

    return (
        X_description_train,
        X_description_validation,
        X_metadata_train,
        X_metadata_validation
    )


# ============================================================
# START
# ============================================================

print(
    "\n=== NEURAL NETWORK LATE FUSION "
    "EXPERIMENT START ===\n"
)


# ============================================================
# [1/7] LOAD DATASET
# ============================================================

print("[1/7] Loading dataset...")

df = pd.read_csv(
    TRAIN_PATH
)

print(
    f"Train shape (raw): {df.shape}"
)


# ============================================================
# [2/7] REMOVE MISSING TARGET
# ============================================================

print(
    "\n[2/7] Removing records with missing target..."
)

df = drop_missing_target(
    df,
    TARGET
)

print(
    f"Train shape after cleaning target: {df.shape}"
)


# ============================================================
# TARGET
# ============================================================

y = (
    df[TARGET]
    .map({
        "popular": 1,
        "unpopular": 0
    })
    .astype(int)
    .values
)


# ============================================================
# [3/7] BUILD RAW TEXT REPRESENTATIONS
# ============================================================

print(
    "\n[3/7] Building raw semantic representations..."
)

print(
    "Description representation:"
)

print(
    "- description"
)

df["description_text"] = df.apply(
    build_description_text,
    axis=1
)

print(
    "\nMetadata + people representation:"
)

print(
    "- genre"
)

print(
    "- country"
)

print(
    "- language"
)

print(
    "- director"
)

print(
    "- writer"
)

print(
    "- production_company"
)

print(
    "- actors"
)

df["metadata_text"] = df.apply(
    build_metadata_text,
    axis=1
)

print(
    "\nText building completed."
)


# ============================================================
# [4/7] GENERATE SBERT EMBEDDINGS
# ============================================================

print(
    "\n[4/7] Generating SBERT embeddings..."
)

embedding_start = time.perf_counter()


# ------------------------------------------------------------
# DESCRIPTION EMBEDDINGS
# ------------------------------------------------------------

print(
    "\nGenerating description embeddings..."
)

X_description = embed_texts(
    df["description_text"].tolist()
)

print(
    f"Description embedding shape: "
    f"{X_description.shape}"
)


# ------------------------------------------------------------
# METADATA EMBEDDINGS
# ------------------------------------------------------------

print(
    "\nGenerating metadata + people embeddings..."
)

X_metadata = embed_texts(
    df["metadata_text"].tolist()
)

print(
    f"Metadata embedding shape: "
    f"{X_metadata.shape}"
)


embedding_time = (
    time.perf_counter() -
    embedding_start
)

print(
    f"\nTotal embedding generation time: "
    f"{embedding_time:.2f} seconds"
)


# ============================================================
# [5/7] PREPARE CROSS-VALIDATION
# ============================================================

print(
    "\n[5/7] Preparing cross-validation..."
)

skf = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

print(
    "CV: 5-fold StratifiedKFold"
)

print(
    f"Random state: {RANDOM_STATE}"
)

print(
    f"Inner validation size: "
    f"{INNER_VALIDATION_SIZE:.0%}"
)


# ============================================================
# RESULT STORAGE
# ============================================================

fold_results = []

oof_predictions = np.full(
    len(df),
    np.nan
)

oof_true = y.copy()


# ============================================================
# [6/7] RUN CROSS-VALIDATION
# ============================================================

print(
    "\n[6/7] Running cross-validation..."
)


for fold, (train_idx, val_idx) in enumerate(
    skf.split(df, y),
    start=1
):

    fold_start = time.perf_counter()

    print(
        f"\n--- Fold {fold}/{N_SPLITS} ---"
    )

    # ========================================================
    # OUTER TRAIN / OUTER VALIDATION
    # ========================================================

    train_fold = df.iloc[
        train_idx
    ].copy()

    val_fold = df.iloc[
        val_idx
    ].copy()

    y_train_full = y[
        train_idx
    ]

    y_val = y[
        val_idx
    ]

    print(
        f"Train size: {len(train_fold)}"
    )

    print(
        f"Validation size: {len(val_fold)}"
    )

    # ========================================================
    # INNER SPLIT
    #
    # IMPORTANT:
    # We split BEFORE fitting preprocessing.
    # ========================================================

    (
        inner_train_idx,
        inner_val_idx
    ) = train_test_split(
        np.arange(
            len(train_fold)
        ),
        test_size=INNER_VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_train_full
    )

    inner_train_fold = (
        train_fold.iloc[
            inner_train_idx
        ].copy()
    )

    inner_val_fold = (
        train_fold.iloc[
            inner_val_idx
        ].copy()
    )

    y_inner_train = (
        y_train_full[
            inner_train_idx
        ]
    )

    y_inner_val = (
        y_train_full[
            inner_val_idx
        ]
    )

    print(
        f"Inner train size: "
        f"{len(inner_train_fold)}"
    )

    print(
        f"Inner validation size: "
        f"{len(inner_val_fold)}"
    )

    # ========================================================
    # INNER PREPROCESSING
    #
    # EVERYTHING IS FIT ONLY ON INNER TRAIN.
    # ========================================================

    inner_preprocessing_params = (
        fit_preprocessor(
            inner_train_fold
        )
    )

    inner_train_processed = (
        transform_preprocessor(
            inner_train_fold,
            inner_preprocessing_params,
            history_df=inner_train_fold
        )
    )

    inner_val_processed = (
        transform_preprocessor(
            inner_val_fold,
            inner_preprocessing_params,
            history_df=inner_train_fold
        )
    )

    # ========================================================
    # INNER TABULAR REPRESENTATION
    # ========================================================

    (
        X_tab_inner_train,
        X_tab_inner_val,
        feature_cols,
        categorical_cols,
        numerical_cols
    ) = prepare_tabular_data(
        inner_train_processed,
        inner_val_processed
    )

    print(
        f"Number of features before "
        f"One-Hot Encoding: "
        f"{len(feature_cols)}"
    )

    print(
        "Categorical features:",
        categorical_cols
    )

    print(
        "Numerical features:",
        numerical_cols
    )

    print(
        f"Number of tabular features after "
        f"One-Hot Encoding: "
        f"{X_tab_inner_train.shape[1]}"
    )

    # ========================================================
    # INNER SBERT REPRESENTATIONS
    # ========================================================

    global_inner_train_indices = (
        train_idx[
            inner_train_idx
        ]
    )

    global_inner_val_indices = (
        train_idx[
            inner_val_idx
        ]
    )

    (
        X_description_inner_train,
        X_description_inner_val,
        X_metadata_inner_train,
        X_metadata_inner_val
    ) = prepare_embedding_data(
        X_description,
        X_metadata,
        global_inner_train_indices,
        global_inner_val_indices
    )

    # ========================================================
    # BUILD INNER MODEL
    #
    # This model exists ONLY to determine best_epoch.
    # ========================================================

    tf.keras.backend.clear_session()

    tf.keras.utils.set_random_seed(
        RANDOM_STATE
    )

    inner_model = (
        build_nn_late_fusion_model(
            description_dim=(
                X_description_inner_train.shape[1]
            ),
            metadata_dim=(
                X_metadata_inner_train.shape[1]
            ),
            tabular_dim=(
                X_tab_inner_train.shape[1]
            )
        )
    )

    # --------------------------------------------------------
    # EARLY STOPPING
    # --------------------------------------------------------

    early_stopping = (
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True
        )
    )

    # ========================================================
    # INNER TRAINING
    # ========================================================

    inner_model_start = (
        time.perf_counter()
    )

    inner_history = inner_model.fit(
        [
            X_description_inner_train,
            X_metadata_inner_train,
            X_tab_inner_train
        ],
        y_inner_train,

        validation_data=(
            [
                X_description_inner_val,
                X_metadata_inner_val,
                X_tab_inner_val
            ],
            y_inner_val
        ),

        epochs=EPOCHS,
        batch_size=BATCH_SIZE,

        callbacks=[
            early_stopping
        ],

        verbose=0
    )

    inner_model_time = (
        time.perf_counter() -
        inner_model_start
    )

    # ========================================================
    # DETERMINE BEST EPOCH
    # ========================================================

    best_epoch = (
        np.argmin(
            inner_history.history[
                "val_loss"
            ]
        ) + 1
    )

    print(
        f"Inner training epochs: "
        f"{len(inner_history.history['loss'])}"
    )

    print(
        f"Best epoch from inner validation: "
        f"{best_epoch}"
    )

    print(
        f"Inner model time: "
        f"{inner_model_time:.2f} seconds"
    )

    # ========================================================
    # FINAL OUTER-FOLD PREPROCESSING
    #
    # NOW we can use the COMPLETE OUTER TRAIN.
    #
    # Outer validation remains completely untouched.
    # ========================================================

    outer_preprocessing_params = (
        fit_preprocessor(
            train_fold
        )
    )

    outer_train_processed = (
        transform_preprocessor(
            train_fold,
            outer_preprocessing_params,
            history_df=train_fold
        )
    )

    outer_val_processed = (
        transform_preprocessor(
            val_fold,
            outer_preprocessing_params,
            history_df=train_fold
        )
    )

    # ========================================================
    # FINAL OUTER TABULAR REPRESENTATION
    # ========================================================

    (
        X_tab_outer_train,
        X_tab_outer_val,
        outer_feature_cols,
        outer_categorical_cols,
        outer_numerical_cols
    ) = prepare_tabular_data(
        outer_train_processed,
        outer_val_processed
    )

    # --------------------------------------------------------
    # Sanity check
    # --------------------------------------------------------

    if outer_feature_cols != feature_cols:

        print(
            "\nWARNING:"
            " Feature columns used in inner and "
            "outer preprocessing differ."
        )

        print(
            "Inner:",
            feature_cols
        )

        print(
            "Outer:",
            outer_feature_cols
        )

    # ========================================================
    # FINAL OUTER SBERT REPRESENTATIONS
    # ========================================================

    global_outer_train_indices = (
        train_idx
    )

    global_outer_val_indices = (
        val_idx
    )

    (
        X_description_outer_train,
        X_description_outer_val,
        X_metadata_outer_train,
        X_metadata_outer_val
    ) = prepare_embedding_data(
        X_description,
        X_metadata,
        global_outer_train_indices,
        global_outer_val_indices
    )

    # ========================================================
    # BUILD FINAL OUTER MODEL
    #
    # This is a NEW model.
    #
    # It is trained on the COMPLETE outer train set.
    # ========================================================

    tf.keras.backend.clear_session()

    tf.keras.utils.set_random_seed(
        RANDOM_STATE
    )

    final_model = (
        build_nn_late_fusion_model(
            description_dim=(
                X_description_outer_train.shape[1]
            ),
            metadata_dim=(
                X_metadata_outer_train.shape[1]
            ),
            tabular_dim=(
                X_tab_outer_train.shape[1]
            )
        )
    )

    # ========================================================
    # FINAL TRAINING
    #
    # No early stopping here.
    #
    # Number of epochs was selected using inner validation.
    # ========================================================

    final_model_start = (
        time.perf_counter()
    )

    final_model.fit(
        [
            X_description_outer_train,
            X_metadata_outer_train,
            X_tab_outer_train
        ],
        y_train_full,

        epochs=best_epoch,
        batch_size=BATCH_SIZE,

        verbose=0
    )

    final_model_time = (
        time.perf_counter() -
        final_model_start
    )

    # ========================================================
    # OUTER VALIDATION PREDICTION
    # ========================================================

    probabilities = (
        final_model.predict(
            [
                X_description_outer_val,
                X_metadata_outer_val,
                X_tab_outer_val
            ],
            batch_size=BATCH_SIZE,
            verbose=0
        )
        .ravel()
    )

    y_pred = (
        probabilities >= 0.5
    ).astype(int)

    # ========================================================
    # OOF PREDICTIONS
    # ========================================================

    oof_predictions[
        val_idx
    ] = y_pred

    # ========================================================
    # OUTER FOLD METRICS
    # ========================================================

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

    fold_time = (
        time.perf_counter() -
        fold_start
    )

    print(
        f"Final training epochs: "
        f"{best_epoch}"
    )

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
        f"Final model time: "
        f"{final_model_time:.2f} seconds"
    )

    print(
        f"Fold time: "
        f"{fold_time:.2f} seconds"
    )

    fold_results.append({
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "best_epoch": best_epoch
    })

    # --------------------------------------------------------
    # CLEANUP
    # --------------------------------------------------------

    del inner_model
    del final_model

    tf.keras.backend.clear_session()


# ============================================================
# OOF PREDICTION COVERAGE
# ============================================================

print(
    "\nOOF prediction coverage:"
)

coverage = np.sum(
    ~np.isnan(oof_predictions)
)

print(
    f"Predictions: "
    f"{coverage} / {len(df)}"
)


# ============================================================
# OOF CONFUSION MATRIX
# ============================================================

oof_predictions_int = (
    oof_predictions.astype(int)
)

cm = confusion_matrix(
    oof_true,
    oof_predictions_int,
    labels=[0, 1]
)

print(
    "\n## OOF Confusion Matrix:\n"
)

print(
    "         Predicted"
)

print(
    "         unpopular  popular"
)

print(
    f"Actual unpopular    "
    f"{cm[0, 0]:5d}     "
    f"{cm[0, 1]:5d}"
)

print(
    f"Actual popular      "
    f"{cm[1, 0]:5d}     "
    f"{cm[1, 1]:5d}"
)


# ============================================================
# OOF METRICS
# ============================================================

oof_accuracy = accuracy_score(
    oof_true,
    oof_predictions_int
)

oof_precision = precision_score(
    oof_true,
    oof_predictions_int,
    zero_division=0
)

oof_recall = recall_score(
    oof_true,
    oof_predictions_int,
    zero_division=0
)

oof_f1 = f1_score(
    oof_true,
    oof_predictions_int,
    zero_division=0
)

print(
    "\n## OOF metrics:\n"
)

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
# [7/7] AGGREGATE CROSS-VALIDATION RESULTS
# ============================================================

print(
    "\n[7/7] Aggregating cross-validation results..."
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

    mean_value = (
        results_df[metric].mean()
    )

    std_value = (
        results_df[metric].std(
            ddof=0
        )
    )

    print(
        f"{metric.capitalize():<10}: "
        f"{mean_value:.4f} ± "
        f"{std_value:.4f}"
    )


# ============================================================
# BEST EPOCH SUMMARY
# ============================================================

print(
    "\n## Best epochs selected by inner validation:\n"
)

print(
    results_df[
        "best_epoch"
    ].to_string(
        index=False
    )
)

print(
    f"\nMean best epoch: "
    f"{results_df['best_epoch'].mean():.2f}"
)


# ============================================================
# FINAL RESULTS
# ============================================================

print(
    "\n=== NEURAL NETWORK LATE FUSION "
    "5-FOLD CV RESULTS ==="
)

print(
    f"Accuracy  : "
    f"{results_df['accuracy'].mean():.4f} ± "
    f"{results_df['accuracy'].std(ddof=0):.4f}"
)

print(
    f"Precision : "
    f"{results_df['precision'].mean():.4f} ± "
    f"{results_df['precision'].std(ddof=0):.4f}"
)

print(
    f"Recall    : "
    f"{results_df['recall'].mean():.4f} ± "
    f"{results_df['recall'].std(ddof=0):.4f}"
)

print(
    f"F1        : "
    f"{results_df['f1'].mean():.4f} ± "
    f"{results_df['f1'].std(ddof=0):.4f}"
)

print(
    "\n=== NEURAL NETWORK LATE FUSION "
    "EXPERIMENT FINISHED ===\n"
)