import pandas as pd
import Orange
import time

from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from collections import Counter

from preprocessing.preprocessing import (
    drop_missing_target,
    preprocess_common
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

SAMPLE_SIZE = 5000          
BEAM_WIDTH = 5
MIN_COVERAGE = 350           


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

# 4. Preprocessing
print("\n[4/8] Applying common preprocessing...")

df, _ = preprocess_common(df, df.copy())

print("    Preprocessing completed.")

#df["ye#ar"] = df["year"].fillna("unknown").astype(str)

df["top_actor_count_cat"] = pd.cut(
    df["top_actor_count"],
    bins=[-1, 0, 1, 2, 10],
    labels=["0", "1", "2", "3+"]
)

df["genre_count_cat"] = pd.cut(
    df["genre_count"],
    bins=[0,1,2,10],
    labels=["1","2","3+"]
)

df["world_income_cat"] = pd.qcut(
    df["world_income"],
    q=5,
    duplicates="drop"
)

df["world_income_cat"] = df["world_income_cat"].astype(str)
df.loc[df["world_income"].isna(), "world_income_cat"] = "unknown"

# ===== ACTOR POPULARITY FEATURES (DISCRETIZATION) =====

# mean
df["actor_popularity_mean_cat"] = pd.qcut(
    df["actor_popularity_mean"],
    q=4,
    duplicates="drop"
).astype(str)

df.loc[df["actor_popularity_mean"].isna(), "actor_popularity_mean_cat"] = "unknown"


# max
df["actor_popularity_max_cat"] = pd.qcut(
    df["actor_popularity_max"],
    q=4,
    duplicates="drop"
).astype(str)

df.loc[df["actor_popularity_max"].isna(), "actor_popularity_max_cat"] = "unknown"


# count (lepiej ręczne przedziały)
df["actor_popularity_count_cat"] = pd.cut(
    df["actor_popularity_count"],
    bins=[-1, 0, 1, 3, 10, 100],
    labels=["0", "1", "2-3", "4-10", "10+"]
).astype(str)

df.loc[df["actor_popularity_count"].isna(), "actor_popularity_count_cat"] = "unknown"

# 5. WYBÓR CECH
print("\n[5/8] Selecting features for CN2...")

FEATURE_COLUMNS = [
    #"year",
    "duration_cat",
    "genre_cat",
    "language_cat",
    "country_cat",
    "director_cat",
    "secondary_director_cat",
    "writer_cat",
    "production_company_cat",
    "top_actor_count_cat",
    "genre_count_cat",
    #"world_income_cat",
    "actor_popularity_mean_cat",
    "actor_popularity_max_cat",
    "actor_popularity_count_cat"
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

coverages = [len(rule.covered_examples) for rule in classifier.rule_list]

print("\nRule coverage statistics:")
print(f"Average coverage: {sum(coverages) / len(coverages):.2f}")
print(f"Max coverage: {max(coverages)}")
print(f"Min coverage: {min(coverages)}")

feature_counts = Counter()

for rule in classifier.rule_list:
    for sel in rule.selectors:
        feature_counts[sel.column] += 1

print("\nFeature usage in rules:")
print(feature_counts)

# ===== MACIERZ POMYŁEK =====
print("\nConfusion Matrix (training data):")

class_names = list(table.domain.class_var.values)

y_true = df[TARGET].astype(str).tolist()
y_true = df[TARGET].astype(str).tolist()

y_pred = []
for row in table:
    pred = classifier(row)
    pred_label = class_names[int(pred)]
    y_pred.append(pred_label)

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=["unpopular", "popular"]
)


print("\nConfusion Matrix (training data):")
print(cm)

print("\nFormatted confusion matrix:")
print("                Predicted")
print("               unpop   pop")
print(f"Actual unpop   {cm[0][0]}   {cm[0][1]}")
print(f"Actual pop     {cm[1][0]}   {cm[1][1]}")

train_accuracy = accuracy_score(y_true, y_pred)
print("\nTraining accuracy:", round(train_accuracy, 4))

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
print(f"sample_size  = {SAMPLE_SIZE}")
print("----------------------\n")

print("\n=== CN2 EXPERIMENT FINISHED ===\n")