# Eksperyment:
# sieć neuronowa na embeddingu całego rekordu
# Każdy film jest zamieniany na jeden tekst, następnie na embedding (SBERT),
# który stanowi wejście do klasyfikatora MLP.

import pandas as pd
import numpy as np
import time

from embeddings.text_builder import build_full_text
from embeddings.embedder import embed_texts

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from sklearn.preprocessing import StandardScaler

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

df = df.dropna(subset=["popularity"])


# ======================
# BUILD TEXT
# ======================
print("\n[3/6] Building text representation...")

df["full_text"] = df.apply(build_full_text, axis=1)


# ======================
# EMBEDDINGS
# ======================
print("\n[4/6] Generating embeddings...")

X = embed_texts(df["full_text"].tolist())

print("Embedding shape:", X.shape)


# ======================
# SCALING
# ======================
print("\n[5/6] Scaling embeddings...")

scaler = StandardScaler()

X = scaler.fit_transform(X)


# ======================
# TARGET
# ======================
y = df["popularity"].map({
    "popular": 1,
    "unpopular": 0
}).values


# ======================
# MODEL
# ======================
print("\n[6/6] Training model with 5-fold cross-validation...")

skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

accuracy_scores = []
precision_scores = []
recall_scores = []
f1_scores = []

all_y_true = []
all_y_pred = []

training_accuracies = []

start_time = time.perf_counter()

fold = 1

for train_idx, val_idx in skf.split(X, y):

    print(f"\n--- Fold {fold}/5 ---")

    X_train = X[train_idx]
    X_val = X[val_idx]

    y_train = y[train_idx]
    y_val = y[val_idx]

    # model dla folda
    model = build_nn_bert_model()

    # trening
    model.fit(X_train, y_train)

    # ======================
    # TRAIN ACCURACY
    # ======================
    y_train_pred = model.predict(X_train)

    train_accuracy = accuracy_score(
        y_train,
        y_train_pred
    )

    training_accuracies.append(train_accuracy)

    print(f"Training accuracy: {train_accuracy:.4f}")

    # ======================
    # VALIDATION
    # ======================
    y_pred = model.predict(X_val)

    # metryki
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

training_time = end_time - start_time


# ======================
# FINAL RESULTS
# ======================
print("\n=== FINAL RESULTS ===")
print(f"Training time: {training_time:.2f} seconds")
print(f"Training accuracy: " f"{np.mean(training_accuracies):.4f}")
print(f"Accuracy:  " f"{np.mean(accuracy_scores):.4f}")
print(f"Precision: " f"{np.mean(precision_scores):.4f}")
print(f"Recall:    " f"{np.mean(recall_scores):.4f}")
print(f"F1:        "f"{np.mean(f1_scores):.4f}")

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

print(f"Actual unpop   {cm[0][0]}   {cm[0][1]}")
print(f"Actual pop     {cm[1][0]}   {cm[1][1]}")


print("\n=== NN BERT EXPERIMENT FINISHED ===\n")