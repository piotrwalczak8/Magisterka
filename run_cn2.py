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

from preprocessing.feature_selection import (
    get_full_feature_set
)

# ============================================================
# KONFIGURACJA
# ============================================================

TRAIN_PATH = "data/train.csv"
TARGET = "popularity"

BEAM_WIDTH = 5
MIN_COVERAGE = 1000


print("\n=== CN2 EXPERIMENT START ===\n")


# ============================================================
# 1. WCZYTANIE DANYCH
# ============================================================

print("[1/7] Loading training data...")

df = pd.read_csv(TRAIN_PATH)

print(f"    Raw data shape: {df.shape}")


# ============================================================
# 2. USUNIĘCIE BRAKÓW TARGETU
# ============================================================

print("\n[2/7] Removing records with missing target...")

df = drop_missing_target(df, TARGET)

print(f"    Data shape after cleaning target: {df.shape}")



# ============================================================
# 4. PREPROCESSING
# ============================================================

print("\n[3/7] Applying common preprocessing...")

df, _ = preprocess_common(df, df.copy())

print("    Preprocessing completed.")


# ============================================================
# DYSKRETYZACJA CECH NUMERYCZNYCH
# ============================================================

# top_actor_count
df["top_actor_count_cat"] = pd.cut(
    df["top_actor_count"],
    bins=[-1, 0, 1, 2, 10],
    labels=["0", "1", "2", "3+"]
).astype(str)


# genre_count
df["genre_count_cat"] = pd.cut(
    df["genre_count"],
    bins=[0, 1, 2, 10],
    labels=["1", "2", "3+"]
).astype(str)


# budget_num
df["budget_num_cat"] = pd.qcut(
    df["budget_num"],
    q=5,
    duplicates="drop"
).astype(str)

df.loc[df["budget_num"].isna(), "budget_num_cat"] = "unknown"


# actor_popularity_mean
df["actor_popularity_mean_cat"] = pd.qcut(
    df["actor_popularity_mean"],
    q=4,
    duplicates="drop"
).astype(str)

df.loc[
    df["actor_popularity_mean"].isna(),
    "actor_popularity_mean_cat"
] = "unknown"


# actor_popularity_max
df["actor_popularity_max_cat"] = pd.qcut(
    df["actor_popularity_max"],
    q=4,
    duplicates="drop"
).astype(str)

df.loc[
    df["actor_popularity_max"].isna(),
    "actor_popularity_max_cat"
] = "unknown"


# actor_popularity_count
df["actor_popularity_count_cat"] = pd.cut(
    df["actor_popularity_count"],
    bins=[-1, 0, 1, 3, 10, 100],
    labels=["0", "1", "2-3", "4-10", "10+"]
).astype(str)

df.loc[
    df["actor_popularity_count"].isna(),
    "actor_popularity_count_cat"
] = "unknown"


# actor_count
df["actor_count_cat"] = pd.cut(
    df["actor_count"],
    bins=[0, 2, 4, 6, 20],
    labels=["1-2", "3-4", "5-6", "7+"]
).astype(str)

df.loc[df["actor_count"].isna(), "actor_count_cat"] = "unknown"


# ============================================================
# REDUKCJA KARDYNALNOŚCI
# ============================================================

TOP_LANGUAGES = 20

top_languages = (
    df["language_cat"]
    .value_counts()
    .nlargest(TOP_LANGUAGES)
    .index
)

df["language_cat"] = df["language_cat"].where(
    df["language_cat"].isin(top_languages),
    "OTHER"
)


TOP_COUNTRIES = 20

top_countries = (
    df["country_cat"]
    .value_counts()
    .nlargest(TOP_COUNTRIES)
    .index
)

df["country_cat"] = df["country_cat"].where(
    df["country_cat"].isin(top_countries),
    "OTHER"
)


TOP_DIRECTORS = 30

top_directors = (
    df["director_cat"]
    .value_counts()
    .nlargest(TOP_DIRECTORS)
    .index
)

df["director_cat"] = df["director_cat"].where(
    df["director_cat"].isin(top_directors),
    "OTHER"
)


TOP_PRODUCTION = 30

top_production = (
    df["production_company_cat"]
    .value_counts()
    .nlargest(TOP_PRODUCTION)
    .index
)

df["production_company_cat"] = df["production_company_cat"].where(
    df["production_company_cat"].isin(top_production),
    "OTHER"
)


# ============================================================
# 5. WYBÓR CECH
# ============================================================

print("\n[4/7] Selecting features for CN2...")


# ============================================================
# CECHY KATEGORIALNE
# ============================================================

categorical_features = [
    "genre_cat",
    "country_cat",
    "language_cat",
    "duration_cat",
    "director_cat",
    "secondary_director_cat",
    "writer_cat",
    "production_company_cat",
    # "actor_1_cat",
    # "actor_2_cat",
    # "actor_3_cat",
    # "actor_4_cat",
    # "actor_5_cat"
]


# ============================================================
# CECHY NUMERYCZNE -> ZDYSKRETYZOWANE
# ============================================================

numerical_features_cat = [
    # "top_actor_count_cat",
    # "genre_count_cat",
    "budget_num_cat",
    # "actor_popularity_mean_cat",
    # "actor_popularity_max_cat",
    # "actor_popularity_count_cat",
    # "actor_count_cat"
]


FEATURE_COLUMNS = (
    categorical_features +
    numerical_features_cat
)



# categorical_cols, numerical_cols = get_full_feature_set(df)
# for col in numerical_cols:

#     new_col = f"{col}_cat"

#     df[new_col] = pd.qcut(
#         df[col],
#         q=4,
#         duplicates="drop"
#     ).astype(str)

#     df.loc[df[col].isna(), new_col] = "unknown"

# FEATURE_COLUMNS = (
#     categorical_cols +
#     [f"{col}_cat" for col in numerical_cols]
# )


columns = FEATURE_COLUMNS + [TARGET]

df = df[columns].astype(str).fillna("unknown")

print(f"    Final dataset shape: {df.shape}")
print(f"    Features used: {FEATURE_COLUMNS}")


# ============================================================
# 6. KONWERSJA DO ORANGE TABLE
# ============================================================

print("\n[5/7] Converting data to Orange Table...")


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


# ============================================================
# 7. TRENOWANIE CN2
# ============================================================

print("\n[6/7] Training CN2 model...")

learner = build_cn2_model(
    beam_width=BEAM_WIDTH,
    min_covered_examples=MIN_COVERAGE
)

start_time = time.perf_counter()

classifier = learner(table)

end_time = time.perf_counter()

training_time = end_time - start_time

print(f"    Training time (CN2): {training_time:.2f} seconds")


# ============================================================
# ANALIZA REGUŁ
# ============================================================

TOP_K = 10

print(f"\nTop {TOP_K} CN2 rules:")

for i, rule in enumerate(classifier.rule_list[:TOP_K], start=1):
    print(f"{i}. {rule}")

print(f"\nNumber of rules: {len(classifier.rule_list)}")


coverages = [
    len(rule.covered_examples)
    for rule in classifier.rule_list
]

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


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\nConfusion Matrix (training data):")


class_names = list(table.domain.class_var.values)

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

print("\nConfusion Matrix:")
print(cm)

print("\nFormatted confusion matrix:")
print("                Predicted")
print("               unpop   pop")
print(f"Actual unpop   {cm[0][0]}   {cm[0][1]}")
print(f"Actual pop     {cm[1][0]}   {cm[1][1]}")


train_accuracy = accuracy_score(y_true, y_pred)

print("\nTraining accuracy:", round(train_accuracy, 4))


# ============================================================
# 8. CROSS-VALIDATION
# ============================================================

print("\n[7/7] Evaluating CN2 model (5-fold CV)...")

results = CrossValidation(
    table,
    [learner],
    k=5
)

accuracy = CA(results)[0]
precision = Precision(results, average="weighted")[0]
recall = Recall(results, average="weighted")[0]
f1 = F1(results, average="weighted")[0]

print("    Cross-validation results:")
print(f"      - accuracy:  {accuracy:.4f}")
print(f"      - precision: {precision:.4f}")
print(f"      - recall:    {recall:.4f}")
print(f"      - f1:        {f1:.4f}")


# ============================================================
# PARAMETRY CN2
# ============================================================

print("\n--- CN2 PARAMETERS ---")

print(f"beam_width   = {BEAM_WIDTH}")
print(f"min_coverage = {MIN_COVERAGE}")

print("----------------------\n")


print("\n=== CN2 EXPERIMENT FINISHED ===\n")