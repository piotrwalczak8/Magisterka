import pandas as pd
import time

from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score

from preprocessing.preprocessing import (
    drop_missing_target,
    preprocess_common
)

from models.neural_network import build_neural_network_model
from evaluation.metrics import evaluate_model


TRAIN_PATH = "data/train.csv"
TEST_PATH = "data/test.csv"
OUTPUT_PATH = "data/predictions_nn.csv"
TARGET = "popularity"


print("\n=== NEURAL NETWORK EXPERIMENT START ===\n")

# 1. Load data
train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

# 2. Clean target
train_df = drop_missing_target(train_df, TARGET)

# 3. Preprocessing
train_df, test_df = preprocess_common(train_df, test_df)

# 4. Features
categorical_cols = [
    "genre_cat",
    "country_cat",
    "language_cat",
    "duration_cat",
    "director_cat",
    "secondary_director_cat",
    "writer_cat",
    "production_company_cat"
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
    "actor_popularity_count"
]

X = train_df[categorical_cols + numerical_cols]

# ---- etykiety numeryczne dla MLP ----
y = train_df[TARGET].map({
    "popular": 1,
    "unpopular": 0
})

# ---- etykiety tekstowe dla evaluate_model ----
y_eval = train_df[TARGET]

X_test = test_df[categorical_cols + numerical_cols]

# 5. Model
model = build_neural_network_model(
    categorical_cols,
    numerical_cols
)

# 6. Train
start_time = time.perf_counter()

# liczba cech po preprocessingu
X_transformed = model.named_steps["preprocess"].fit_transform(X)

print("\nFeature matrix shape after preprocessing:")
print(X_transformed.shape)
print("Number of features used by neural network:", X_transformed.shape[1])

model.fit(X, y)


end_time = time.perf_counter()

train_time = end_time - start_time
print(f"Training time: {train_time:.2f} seconds")

# === CONFUSION MATRIX ===
print("\nGenerating confusion matrix...")

# predykcja na train
y_pred_numeric = model.predict(X)

# zamiana na etykiety tekstowe
y_pred_labels = pd.Series(y_pred_numeric).map({
    1: "popular",
    0: "unpopular"
})

# macierz pomyłek
cm = confusion_matrix(
    y_eval,
    y_pred_labels,
    labels=["unpopular", "popular"]
)

print("\nConfusion Matrix:")
print(cm)

print("\nFormatted confusion matrix:")
print("                Predicted")
print("               unpop   pop")
print(f"Actual unpop   {cm[0][0]}   {cm[0][1]}")
print(f"Actual pop     {cm[1][0]}   {cm[1][1]}")

train_accuracy = accuracy_score(y_eval, y_pred_labels)
print("\nTraining accuracy:", round(train_accuracy, 4))

# 7. Evaluate (używamy tekstowych etykiet)
results = evaluate_model(model, X, y, cv=5)

print("Cross-validation results:")
for k, v in results.items():
    print(f"{k}: {v:.4f}")

# 8. Predict
pred_numeric = model.predict(X_test)

# zamiana 0/1 z powrotem na etykiety tekstowe
pred_labels = pd.Series(pred_numeric).map({
    1: "popular",
    0: "unpopular"
})

test_df[TARGET] = pred_labels
test_df.to_csv(OUTPUT_PATH, index=False)

print("\n=== NEURAL NETWORK EXPERIMENT FINISHED ===\n")