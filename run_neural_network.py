import pandas as pd
import time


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
    "country",
    "language",
    "duration_cat"
]
numerical_cols = ["year"]

X = train_df[categorical_cols + numerical_cols]
y = train_df[TARGET].map({
        "popular": 1,
        "unpopular": 0
    })
X_test = test_df[categorical_cols + numerical_cols]

# 5. Model
model = build_neural_network_model(
    categorical_cols,
    numerical_cols
)

# 6. Train
start_time = time.perf_counter()
model.fit(X, y)
end_time = time.perf_counter()

train_time = end_time - start_time
print(f"Training time: {train_time:.2f} seconds")

# 7. Evaluate
results = evaluate_model(model, X, y, cv=2)

print("Cross-validation results:")
for k, v in results.items():
    print(f"{k}: {v:.4f}")

# # 8. Predict
test_df[TARGET] = model.predict(X_test)
test_df.to_csv(OUTPUT_PATH, index=False)

print("\n=== NEURAL NETWORK EXPERIMENT FINISHED ===\n")
