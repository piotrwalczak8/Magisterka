import pandas as pd
import numpy as np
import time

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from preprocessing.preprocessing import (
    drop_missing_target
)

from embeddings.text_builder import (
    build_full_text
)

from embeddings.embedder import (
    embed_texts
)

from models.neural_network_bert import (
    build_nn_bert_model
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

print(
    "\n=== NEURAL NETWORK SBERT EXPERIMENT START ===\n"
)


# ============================================================
# 1. LOAD DATASET
# ============================================================

print("[1/7] Loading dataset...")

df = pd.read_csv(
    TRAIN_PATH
)

print(
    f"Train shape (raw): {df.shape}"
)


# ============================================================
# 2. REMOVE MISSING TARGET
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

y = df[TARGET].map({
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
# 3. BUILD RAW TEXT REPRESENTATION
# ============================================================

print(
    "\n[3/7] Building raw text representations..."
)

print(
    "Using raw columns only:"
)

print(
    "  - genre"
)

print(
    "  - country"
)

print(
    "  - language"
)

print(
    "  - duration"
)

print(
    "  - director"
)

print(
    "  - writer"
)

print(
    "  - production_company"
)

print(
    "  - actors"
)

print(
    "  - description"
)

text_start = time.perf_counter()

texts = df.apply(
    build_full_text,
    axis=1
).tolist()

text_time = (
    time.perf_counter()
    - text_start
)

print(
    f"Text building time: "
    f"{text_time:.2f} seconds"
)


# ============================================================
# 4. GENERATE SBERT EMBEDDINGS
# ============================================================
#
# Embeddings are generated once because the text consists
# exclusively of raw input columns and does not depend on
# the target or fold-specific feature engineering.
# ============================================================

print(
    "\n[4/7] Generating SBERT embeddings..."
)

embedding_start = time.perf_counter()

X_embeddings = embed_texts(
    texts
)

embedding_time = (
    time.perf_counter()
    - embedding_start
)

print(
    f"Embedding shape: "
    f"{X_embeddings.shape}"
)

print(
    f"Embedding generation time: "
    f"{embedding_time:.2f} seconds"
)


# ============================================================
# 5. CROSS-VALIDATION
# ============================================================

print(
    "\n[5/7] Preparing cross-validation..."
)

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

oof_predictions = np.full(
    len(df),
    -1,
    dtype=int
)


# ============================================================
# RUN CROSS-VALIDATION
# ============================================================

print(
    "\n[6/7] Running cross-validation..."
)


for fold, (train_idx, val_idx) in enumerate(
    cv.split(X_embeddings, y),
    start=1
):

    print(
        f"\n--- Fold {fold}/{N_SPLITS} ---"
    )

    fold_start = time.perf_counter()


    # ========================================================
    # SPLIT
    # ========================================================

    X_train_embeddings = X_embeddings[
        train_idx
    ]

    X_val_embeddings = X_embeddings[
        val_idx
    ]

    y_train = y.iloc[
        train_idx
    ]

    y_val = y.iloc[
        val_idx
    ]


    print(
        f"Train size: {len(train_idx)}"
    )

    print(
        f"Validation size: {len(val_idx)}"
    )

    print(
        f"Embedding dimensions: "
        f"{X_train_embeddings.shape[1]}"
    )


    # ========================================================
    # STANDARDIZATION
    # ========================================================
    #
    # IMPORTANT:
    #
    # Scaler is fitted ONLY on the training fold.
    #
    # Validation fold is transformed using parameters
    # learned exclusively from training data.
    # ========================================================

    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        X_train_embeddings
    )

    X_val = scaler.transform(
        X_val_embeddings
    )


    # ========================================================
    # BUILD MODEL
    # ========================================================

    model = build_nn_bert_model()


    # ========================================================
    # TRAIN
    # ========================================================

    print(
        "Training neural network..."
    )

    model_start = time.perf_counter()

    model.fit(
        X_train,
        y_train
    )


    # ========================================================
    # VALIDATION PREDICTION
    # ========================================================

    y_pred = model.predict(
        X_val
    )

    model_time = (
        time.perf_counter()
        - model_start
    )


    # ========================================================
    # STORE OOF PREDICTIONS
    # ========================================================

    oof_predictions[
        val_idx
    ] = y_pred


    # ========================================================
    # METRICS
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


    # ========================================================
    # FOLD RESULTS
    # ========================================================

    fold_time = (
        time.perf_counter()
        - fold_start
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
        f"Model time: {model_time:.2f} seconds"
    )

    print(
        f"Fold time : {fold_time:.2f} seconds"
    )


# ============================================================
# OOF COVERAGE
# ============================================================

print(
    "\nOOF prediction coverage:"
)

oof_count = np.sum(
    oof_predictions != -1
)

print(
    f"Predictions: "
    f"{oof_count} / {len(df)}"
)


if oof_count != len(df):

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
# AGGREGATE CV RESULTS
# ============================================================

print(
    "\n[7/7] Aggregating cross-validation results..."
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
# FINAL RESULTS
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


print(
    "\n=== NEURAL NETWORK SBERT 5-FOLD CV RESULTS ==="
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
    "\n=== NEURAL NETWORK SBERT EXPERIMENT FINISHED ===\n"
)