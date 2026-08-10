import pandas as pd
import time

from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score

from preprocessing.preprocessing import (
    drop_missing_target,
    preprocess_common
)

from preprocessing.feature_selection import (
    get_full_feature_set
)

from models.naive_bayes import build_naive_bayes_model
from evaluation.metrics import evaluate_model


# ======================
# KONFIGURACJA
# ======================
TRAIN_PATH = "data/train.csv"
TARGET = "popularity"


print("\n=== NAIVE BAYES EXPERIMENT START ===\n")

# 1. Wczytanie danych
print("[1/7] Loading datasets...")
train_df = pd.read_csv(TRAIN_PATH)

print(f"    Train shape (raw): {train_df.shape}")

# 2. Usunięcie braków w etykiecie
print("\n[2/7] Removing records with missing target...")
train_df = drop_missing_target(train_df, TARGET)

print(f"    Train shape after cleaning target: {train_df.shape}")

# 3. Preprocessing wspólny
print("\n[3/7] Applying common preprocessing...")

train_df, _ = preprocess_common(train_df, train_df)

# fill NaN dla actor popularity
for col in [
    "actor_popularity_mean",
    "actor_popularity_max",
    "actor_popularity_count"
]:
    median = train_df[col].median()
    train_df[col] = train_df[col].fillna(median)

print("    Preprocessing completed.")

# 4. Wybór cech
print("\n[4/7] Selecting features...")

categorical_cols, numerical_cols = get_full_feature_set(train_df)

print(f"    Categorical features: {categorical_cols}")
print(f"    Numerical features: {numerical_cols}")

X = train_df[categorical_cols + numerical_cols]
y = train_df[TARGET]

# 5. Budowa modelu
print("\n[5/7] Building Naive Bayes model...")

model = build_naive_bayes_model(
    categorical_cols,
    numerical_cols
)

print("    Model pipeline created.")

# 6. Trenowanie
print("\n[6/7] Training model...")

start_time = time.perf_counter()

model.fit(X, y)

end_time = time.perf_counter()

train_time = end_time - start_time

print(f"Training time: {train_time:.2f} seconds")
print("    Model training finished.")

# === CONFUSION MATRIX ===
print("\nGenerating confusion matrix...")

y_pred = model.predict(X)

cm = confusion_matrix(
    y,
    y_pred,
    labels=["unpopular", "popular"]
)

print("\nConfusion Matrix:")
print(cm)

print("\nFormatted confusion matrix:")
print("                Predicted")
print("               unpop   pop")
print(f"Actual unpop   {cm[0][0]}   {cm[0][1]}")
print(f"Actual pop     {cm[1][0]}   {cm[1][1]}")

train_accuracy = accuracy_score(y, y_pred)

print("\nTraining accuracy:", round(train_accuracy, 4))

# 7. Ewaluacja
print("\n[7/7] Evaluating model using cross-validation...")

results = evaluate_model(model, X, y, cv=5)

print("    Cross-validation results:")

for metric, value in results.items():
    print(f"      - {metric}: {value:.4f}")

print("\n=== NAIVE BAYES EXPERIMENT FINISHED ===\n")