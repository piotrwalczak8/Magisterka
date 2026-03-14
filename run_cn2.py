import pandas as pd
import Orange
import time

from preprocessing.preprocessing import (
    drop_missing_target,
    duration_category_5
)

from models.cn2 import build_cn2_model
from Orange.evaluation import (
    CrossValidation,
    CA,
    Precision,
    Recall,
    F1
)

# KONFIGURACJA
TRAIN_PATH = "data/train.csv"
TARGET = "popularity"

SAMPLE_SIZE = 8000          
BEAM_WIDTH = 20
MIN_COVERAGE = 20           


print("\n=== CN2 EXPERIMENT START ===\n")

# 1. Wczytanie danych
print("[1/8] Loading training data...")
df = pd.read_csv(TRAIN_PATH)
print(f"    Raw data shape: {df.shape}")

# 2. Usunięcie braków w etykiecie
print("\n[2/8] Removing records with missing target...")
df = drop_missing_target(df, TARGET)
print(f"    Data shape after cleaning target: {df.shape}")

# 3. Próbkowanie
print("\n[3/8] Sampling data for CN2...")
df = df.sample(n=SAMPLE_SIZE, random_state=42)
print(f"    Sampled data shape: {df.shape}")

# 4. Dyskretyzacja cech
print("\n[4/8] Discretizing features...")

# duration → 5 kategorii
df["duration_cat"] = df["duration"].apply(duration_category_5)

# year → 3 kwantyle
df["year"] = pd.to_numeric(df["year"], errors="coerce")
df["year_cat"] = pd.qcut(
    df["year"],
    q=3,
    labels=["old", "mid", "new"]
)

# genre → pierwszy gatunek
df["genre_cat"] = df["genre"].astype(str).apply(
    lambda x: x.split(",")[0].strip() if x != "nan" else "unknown"
)

# language → pierwszy język
df["language"] = df["language"].astype(str).apply(
    lambda x: x.split(",")[0].strip() if x != "nan" else "unknown"
)

# country → pierwszy kraj
df["country"] = df["country"].astype(str).apply(
    lambda x: x.split(",")[0].strip() if x != "nan" else "unknown"
)

print("    Discretization completed.")

# 5. WYBÓR CECH (EKSPERYMENTY)
print("\n[5/8] Selecting features for CN2...")

FEATURE_COLUMNS = [
    "year_cat",
    "duration_cat",
    "genre_cat",
    "language",
    "country",
]

columns = FEATURE_COLUMNS + [TARGET]

df = df[columns].astype(str).fillna("unknown")
print(f"    Final dataset shape: {df.shape}")
print(f"    Features used: {FEATURE_COLUMNS}")

# 6. Konwersja do Orange Table
print("\n[6/8] Converting data to Orange Table...")

features = [
    Orange.data.DiscreteVariable(
        col,
        df[col].unique().tolist()
    )
    for col in FEATURE_COLUMNS
]

target = Orange.data.DiscreteVariable(
    TARGET,
    df[TARGET].unique().tolist()
)

domain = Orange.data.Domain(features, target)
table = Orange.data.Table(domain, df.values.tolist())

print("    Orange Table ready.")

# 7. Trenowanie CN2
print("\n[7/8] Training CN2 model...")
learner = build_cn2_model(
    beam_width=BEAM_WIDTH,
    min_coverage=MIN_COVERAGE
)

start_time = time.perf_counter()
classifier = learner(table)
end_time = time.perf_counter()

training_time = end_time - start_time
print(f"    Training time (CN2): {training_time:.2f} seconds")


TOP_K = 10

print(f"\nTop {TOP_K} CN2 rules:")
for i, rule in enumerate(classifier.rule_list[:TOP_K], start=1):
    print(f"{i}. {rule}")

print(f"\nNumber of rules: {len(classifier.rule_list)}")

# 8. Walidacja krzyżowa
print("\n[8/8] Evaluating CN2 model (5-fold CV)...")

results = CrossValidation(table, [learner], k=5)
accuracy = CA(results)[0]
precision = Precision(results, average="weighted")[0]
recall = Recall(results, average="weighted")[0]
f1 = F1(results, average="weighted")[0]

print("    Cross-validation results:")
print(f"      - accuracy:  {accuracy:.4f}")
print(f"      - precision: {precision:.4f}")
print(f"      - recall:    {recall:.4f}")
print(f"      - f1:        {f1:.4f}")

print("\n--- CN2 PARAMETERS ---")
print(f"beam_width   = {BEAM_WIDTH}")
print(f"min_coverage = {MIN_COVERAGE}")
print(f"sample_size = {SAMPLE_SIZE}")
print("----------------------\n")
print("\n=== CN2 EXPERIMENT FINISHED ===\n")
