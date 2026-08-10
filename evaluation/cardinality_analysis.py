import pandas as pd
from collections import Counter

# ======================
# LOAD DATA
# ======================

df = pd.read_csv("../data/train.csv")

# ======================
# COLUMNS TO ANALYZE
# ======================

columns_to_analyze = [
    "actors",
    "writer",
    "director",
    "production_company",
    "budget",
    "language",
    "duration",
    "country",
    "year",
    "genre"
]

# ======================
# MULTI-VALUE COLUMNS
# ======================

multi_value_columns = [
    "actors",
    "writer",
    "director",
    "production_company",
    "language",
    "country",
    "genre"
]

# ======================
# ATOMIC CARDINALITY
# ======================

def calculate_atomic_cardinality(series):

    unique_values = set()

    for value in series.dropna():

        parts = str(value).split(",")

        for part in parts:

            cleaned = part.strip()

            if cleaned:
                unique_values.add(cleaned)

    return len(unique_values)

# ======================
# TOP VALUES
# ======================

def get_top_values(series, multi_value=False, top_n=10):

    counter = Counter()

    for value in series.dropna():

        if multi_value:

            parts = str(value).split(",")

            for part in parts:

                cleaned = part.strip()

                if cleaned:
                    counter[cleaned] += 1

        else:

            counter[str(value).strip()] += 1

    return counter.most_common(top_n)

# ======================
# CARDINALITY ANALYSIS
# ======================

results = []

for column in columns_to_analyze:

    record_cardinality = df[column].nunique(dropna=True)

    if column in multi_value_columns:

        atomic_cardinality = calculate_atomic_cardinality(
            df[column]
        )

    else:

        atomic_cardinality = record_cardinality

    results.append({
        "feature": column,
        "record_cardinality": record_cardinality,
        "atomic_cardinality": atomic_cardinality
    })

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="atomic_cardinality",
    ascending=False
)

# ======================
# PRINT CARDINALITY
# ======================

print("\n=== CARDINALITY ANALYSIS ===\n")

print(results_df)

# ======================
# SAVE CARDINALITY CSV
# ======================

results_df.to_csv(
    "cardinality_analysis.csv",
    index=False
)

# ======================
# TOP 10 VALUES
# ======================

top_rows = []

print("\n=== TOP 10 VALUES ===\n")

for column in columns_to_analyze:

    print(f"\n--- {column.upper()} ---")

    top_values = get_top_values(
        df[column],
        multi_value=(column in multi_value_columns),
        top_n=10
    )

    for value, count in top_values:

        print(f"{value}: {count}")

        top_rows.append({
            "feature": column,
            "value": value,
            "count": count
        })

# ======================
# SAVE TOP VALUES CSV
# ======================

top_values_df = pd.DataFrame(top_rows)

top_values_df.to_csv(
    "top_values_analysis.csv",
    index=False
)

print("\nCSV saved:")
print("- cardinality_analysis.csv")
print("- top_values_analysis.csv")