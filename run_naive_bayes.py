import pandas as pd
import time


from preprocessing.preprocessing import (
    drop_missing_target,
    preprocess_common
)

from models.naive_bayes import build_naive_bayes_model
from evaluation.metrics import evaluate_model


# ======================
# KONFIGURACJA
# ======================
TRAIN_PATH = "data/train.csv"
TEST_PATH = "data/test.csv"
OUTPUT_PATH = "data/predictions_nb.csv"
TARGET = "popularity"


print("\n=== NAIVE BAYES EXPERIMENT START ===\n")

# 1. Wczytanie danych
print("[1/8] Loading datasets...")
train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

print(f"    Train shape (raw): {train_df.shape}")
print(f"    Test shape: {test_df.shape}")

# 2. Usunięcie braków w etykiecie
print("\n[2/8] Removing records with missing target...")
train_df = drop_missing_target(train_df, TARGET)
print(f"    Train shape after cleaning target: {train_df.shape}")

# 3. Preprocessing wspólny
print("\n[3/8] Applying common preprocessing...")
train_df, test_df = preprocess_common(train_df, test_df)
print("    Preprocessing completed.")

# 4. Wybór cech
print("\n[4/8] Selecting features...")
categorical_cols = [
    "genre_cat",
    "country",
    "language",
    "duration_cat"
]
numerical_cols = ["year"]

print(f"    Categorical features: {categorical_cols}")
print(f"    Numerical features: {numerical_cols}")

X = train_df[categorical_cols + numerical_cols]
y = train_df[TARGET]
X_test = test_df[categorical_cols + numerical_cols]

# 5. Budowa modelu
print("\n[5/8] Building Naive Bayes model...")
model = build_naive_bayes_model(
    categorical_cols,
    numerical_cols
)
print("    Model pipeline created.")

# 6. Trenowanie
print("\n[6/8] Training model...")
start_time = time.perf_counter()
model.fit(X, y)
end_time = time.perf_counter()

train_time = end_time - start_time
print(f"Training time: {train_time:.2f} seconds")
print("    Model training finished.")

# 7. Ewaluacja
print("\n[7/8] Evaluating model using cross-validation...")
results = evaluate_model(model, X, y, cv=5)

print("    Cross-validation results:")
for metric, value in results.items():
    print(f"      - {metric}: {value:.4f}")

# 8. Predykcja i zapis
print("\n[8/8] Generating predictions for test set...")
test_predictions = model.predict(X_test)

test_df[TARGET] = test_predictions
test_df.to_csv(OUTPUT_PATH, index=False)

print(f"    Predictions saved to: {OUTPUT_PATH}")

print("\n=== NAIVE BAYES EXPERIMENT FINISHED ===\n")
