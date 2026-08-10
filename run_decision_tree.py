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

from models.decision_tree import build_decision_tree_model
from evaluation.metrics import evaluate_model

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

# 3. Preprocessing danych
print("\n[3/7] Applying common preprocessing...")
train_df, _ = preprocess_common(train_df, train_df)
print("    Preprocessing completed.")

# 4. Wybór cech
print("\n[4/7] Selecting features...")

categorical_cols, numerical_cols = get_full_feature_set(train_df)

print(f"    Categorical features: {categorical_cols}")
print(f"    Numerical features: {numerical_cols}")

X = train_df[categorical_cols + numerical_cols]
y = train_df[TARGET]

# 5. Budowa modelu
print("\n[5/7] Building Decision Tree model...")
model = build_decision_tree_model(
    categorical_cols,
    numerical_cols
)

print("    Model pipeline created.")

# 6. Trenowanie
print("\n[6/7] Training model...")

start_time = time.perf_counter()

model.fit(X, y)

end_time = time.perf_counter()

training_time = end_time - start_time

print(f"    Model training finished.")
print(f"    Training time (Decision Tree): {training_time:.4f} seconds")

tree = model.named_steps["classifier"]

print("\nTree statistics:")
print("Depth:", tree.get_depth())
print("Number of leaves:", tree.get_n_leaves())

# === MACIERZ POMYŁEK ===
print("\n    Generating confusion matrix...")

y_pred = model.predict(X)

cm = confusion_matrix(y, y_pred)

print("\nConfusion Matrix:")
print(cm)

train_accuracy = accuracy_score(y, y_pred)

print("\nTraining accuracy:", round(train_accuracy, 4))

# 7. Ewaluacja
print("\n[7/7] Evaluating model using cross-validation...")

results = evaluate_model(model, X, y, cv=5)

print("    Cross-validation results:")

for metric, value in results.items():
    print(f"      - {metric}: {value:.4f}")

print("\n=== DECISION TREE EXPERIMENT FINISHED ===\n")