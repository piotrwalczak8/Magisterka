# Eksperyment: 
# sieć neuronowa na embeddingu całego rekordu
# Każdy film jest zamieniany na jeden tekst, następnie na embedding (SBERT),
# który stanowi wejście do klasyfikatora MLP.

import pandas as pd

from embeddings.text_builder import build_full_text
from embeddings.embedder import embed_texts

from sklearn.model_selection import train_test_split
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
# EMBEDDING
# ======================
print("\n[4/6] Generating embeddings...")
X = embed_texts(df["full_text"].tolist())

print("Embedding shape:", X.shape)

# ======================
# SCALING (VERY IMPORTANT)
# ======================
print("\n[5/6] Scaling features...")
scaler = StandardScaler()
X = scaler.fit_transform(X)

# ======================
# TARGET
# ======================
y = df["popularity"].map({
    "popular": 1,
    "unpopular": 0
})

# ======================
# SPLIT (STRATIFIED)
# ======================
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"\nTrain size: {X_train.shape}")
print(f"Validation size: {X_val.shape}")

# ======================
# MODEL
# ======================
print("\n[6/6] Training model...")
model = build_nn_bert_model()

model.fit(X_train, y_train)

y_train_pred = model.predict(X_train)

train_accuracy = accuracy_score(y_train, y_train_pred)

print("\nTraining accuracy:", round(train_accuracy, 4))

# ======================
# PREDICTIONS
# ======================
y_pred = model.predict(X_val)

# ======================
# METRICS
# ======================
print("\n=== RESULTS ===")

accuracy = accuracy_score(y_val, y_pred)
precision = precision_score(y_val, y_pred)
recall = recall_score(y_val, y_pred)
f1 = f1_score(y_val, y_pred)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1:        {f1:.4f}")

# ======================
# CONFUSION MATRIX
# ======================
cm = confusion_matrix(y_val, y_pred)

print("\nConfusion Matrix:")
print(cm)

print("\nFormatted confusion matrix:")
print("                Predicted")
print("               unpop   pop")
print(f"Actual unpop   {cm[0][0]}   {cm[0][1]}")
print(f"Actual pop     {cm[1][0]}   {cm[1][1]}")

print("\n=== NN BERT EXPERIMENT FINISHED ===\n")