import pandas as pd
import time

from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score

from preprocessing.preprocessing import (
    drop_missing_target,
    preprocess_common
)

from models.decision_tree import build_decision_tree_model
from evaluation.metrics import evaluate_model

# Konfiguracja
TRAIN_PATH = "data/train.csv"
TEST_PATH = "data/test.csv"
OUTPUT_PATH = "data/predictions_dt.csv"
TARGET = "popularity"


print("\n=== DECISION TREE EXPERIMENT START ===\n")

# 1. Wczytanie danych
print("[1/8] Loading datasets...")
train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

print(f"    Train shape (raw): {train_df.shape}")
print(f"    Test shape: {test_df.shape}")

# 2. Usunięcie braków etykiety
print("\n[2/8] Removing records with missing target...")
train_df = drop_missing_target(train_df, TARGET)
print(f"    Train shape after cleaning target: {train_df.shape}")

# 3. Preprocessing danych
print("\n[3/8] Applying common preprocessing...")
train_df, test_df = preprocess_common(train_df, test_df)
print("    Preprocessing completed.")

# 4. Wybór cech
print("\n[4/8] Selecting features...")
categorical_cols = [
    "genre_cat",
    "country_cat",
    "language_cat",
    "duration_cat",
    "director_cat",
    "secondary_director_cat",
    "writer_cat",
    "production_company_cat",
    "actor_1_cat",
    "actor_2_cat",
    "actor_3_cat",
    "actor_4_cat",
    "actor_5_cat"
]

numerical_cols = [
    #"year", 
    "top_actor_count", 
    "genre_count",
    "budget_num",
    #"usa_income",
    #"world_income",
    "actor_popularity_mean",
    "actor_popularity_max",
    "actor_popularity_count",
    #"has_budget",
    "actor_count"
    ]

actor_cols = [
    c for c in train_df.columns
    if c.startswith("actor_")
    and train_df[c].dtype in ["int64", "float64"]
    and c not in [
        "actor_popularity_mean",
        "actor_popularity_max",
        "actor_popularity_count",
        "actor_count"
    ]
]
numerical_cols += actor_cols


print(f"    Categorical features: {categorical_cols}")
print(f"    Numerical features: {numerical_cols}")

X = train_df[categorical_cols + numerical_cols]
y = train_df[TARGET]

X_test = test_df[categorical_cols + numerical_cols]

# 5. Budowa modelu
print("\n[5/8] Building Decision Tree model...")
model = build_decision_tree_model(
    categorical_cols,
    numerical_cols
)
print("    Model pipeline created.")

# 6. Trenowanie
print("\n[6/8] Training model...")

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
print("\n[7/8] Evaluating model using cross-validation...")
results = evaluate_model(model, X, y, cv=5)


print("    Cross-validation results:")
for metric, value in results.items():
    print(f"      - {metric}: {value:.4f}")

# 8. Predykcja i zapis wyników
print("\n[8/8] Generating predictions for test set...")
test_predictions = model.predict(X_test)

test_df[TARGET] = test_predictions
test_df.to_csv(OUTPUT_PATH, index=False)

print(f"    Predictions saved to: {OUTPUT_PATH}")

print("\n=== DECISION TREE EXPERIMENT FINISHED ===\n")