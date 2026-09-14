# Eksperyment:
# hybrydowa sieć neuronowa (embedding + cechy tabelaryczne)
#
# Dane tekstowe:
# - aktorzy
# - opis filmu
# zamieniane są na embeddingi SBERT.
#
# Dane tabelaryczne:
# - metadata filmu
# - cechy aktorów
# - feature engineering
# są kodowane oraz skalowane.
#
# Następnie embeddingi i cechy tabelaryczne
# są łączone w jeden wektor wejściowy do MLP.
#
# Model oceniany jest przy użyciu
# 5-fold Stratified Cross-Validation.


import pandas as pd
import numpy as np
import time

from embeddings.embedder import embed_texts

from preprocessing.preprocessing import (
    drop_missing_target,
    preprocess_common
)

from preprocessing.feature_selection import (
    get_full_feature_set
)

from sklearn.model_selection import StratifiedKFold

from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from models.neural_network_bert import build_nn_bert_model


# ======================
# LOAD DATA
# ======================
print("\n[1/6] Loading data...")

df = pd.read_csv("data/train.csv")

print(f"Data shape: {df.shape}")


# ======================
# CLEAN TARGET
# ======================
print("\n[2/6] Cleaning target...")

df = drop_missing_target(
    df,
    "popularity"
)


# ======================
# PREPROCESSING
# ======================
print("\n[3/6] Preprocessing...")

df, _ = preprocess_common(
    df,
    df.copy()
)


# ======================
# FEATURE SELECTION
# ======================
categorical_cols, numerical_cols = get_full_feature_set(df)

X_tabular = df[
    categorical_cols + numerical_cols
]

X_tabular = pd.get_dummies(
    X_tabular
).fillna(0)


# ======================
# EMBEDDINGS
# ======================
print("\n[4/6] Generating embeddings...")

df["actors_text"] = df["actors"].fillna("")

df["description_text"] = (
    df["description"]
    .fillna("")
)

X_actors = embed_texts(
    df["actors_text"].tolist()
)

X_desc = embed_texts(
    df["description_text"].tolist()
)


# ======================
# TARGET
# ======================
y = df["popularity"].map({
    "popular": 1,
    "unpopular": 0
}).values


# ======================
# CROSS VALIDATION
# ======================
print("\n[5/6] Training model with 5-fold cross-validation...")

skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

accuracy_scores = []
precision_scores = []
recall_scores = []
f1_scores = []

training_accuracies = []

all_y_true = []
all_y_pred = []

fold = 1

start_time = time.perf_counter()

for train_idx, val_idx in skf.split(X_tabular, y):

    print(f"\n--- Fold {fold}/5 ---")

    # ======================
    # SPLIT
    # ======================
    X_tab_train = X_tabular.iloc[train_idx]
    X_tab_val = X_tabular.iloc[val_idx]

    X_act_train = X_actors[train_idx]
    X_act_val = X_actors[val_idx]

    X_desc_train = X_desc[train_idx]
    X_desc_val = X_desc[val_idx]

    y_train = y[train_idx]
    y_val = y[val_idx]

    # ======================
    # SCALING
    # ======================
    scaler = StandardScaler()

    X_tab_train = scaler.fit_transform(
        X_tab_train
    )

    X_tab_val = scaler.transform(
        X_tab_val
    )

    # ======================
    # TABULAR WEIGHT
    # ======================
    # X_tab_train = X_tab_train * 2

    # X_tab_val = X_tab_val * 2

    # ======================
    # CONCATENATION - łączenie różnych reprezentacji danych w jeden wspólny wektor wejściowy dla sieci neuronowej
    # ======================
    X_train = np.hstack([
        X_act_train,
        X_desc_train,
        X_tab_train
    ])

    X_val = np.hstack([
        X_act_val,
        X_desc_val,
        X_tab_val
    ])

    # ======================
    # MODEL
    # ======================
    model = build_nn_bert_model()

    model.fit(
        X_train,
        y_train
    )

    # ======================
    # TRAIN ACCURACY
    # ======================
    y_train_pred = model.predict(
        X_train
    )

    train_accuracy = accuracy_score(
        y_train,
        y_train_pred
    )

    training_accuracies.append(
        train_accuracy
    )

    print(
        f"Training accuracy: "
        f"{train_accuracy:.4f}"
    )

    # ======================
    # VALIDATION
    # ======================
    y_pred = model.predict(X_val)

    # metrics
    accuracy_scores.append(
        accuracy_score(y_val, y_pred)
    )

    precision_scores.append(
        precision_score(y_val, y_pred)
    )

    recall_scores.append(
        recall_score(y_val, y_pred)
    )

    f1_scores.append(
        f1_score(y_val, y_pred)
    )

    # confusion matrix globalna
    all_y_true.extend(y_val)

    all_y_pred.extend(y_pred)

    fold += 1


end_time = time.perf_counter()

training_time = (
    end_time - start_time
)


# ======================
# FINAL RESULTS
# ======================
print("\n=== FINAL RESULTS ===")

print(
    f"Training time: "
    f"{training_time:.2f} seconds"
)

print(
    f"Training accuracy: "
    f"{np.mean(training_accuracies):.4f}"
)

print(
    f"Accuracy:  "
    f"{np.mean(accuracy_scores):.4f}"
)

print(
    f"Precision: "
    f"{np.mean(precision_scores):.4f}"
)

print(
    f"Recall:    "
    f"{np.mean(recall_scores):.4f}"
)

print(
    f"F1:        "
    f"{np.mean(f1_scores):.4f}"
)


# ======================
# CONFUSION MATRIX
# ======================
cm = confusion_matrix(
    all_y_true,
    all_y_pred
)

print("\nFormatted confusion matrix:")

print("                Predicted")
print("               unpop   pop")

print(
    f"Actual unpop   "
    f"{cm[0][0]}   {cm[0][1]}"
)

print(
    f"Actual pop     "
    f"{cm[1][0]}   {cm[1][1]}"
)


print(
    "\n=== HYBRID NN BERT "
    "EXPERIMENT FINISHED ===\n"
)