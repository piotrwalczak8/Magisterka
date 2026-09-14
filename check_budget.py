import pandas as pd
import re


def parse_money(x):
    if pd.isna(x):
        return 0

    numbers = re.findall(r"\d+", str(x))

    if not numbers:
        return 0

    return int("".join(numbers))


# Wczytanie surowego train.csv
df = pd.read_csv("data/train.csv")

# Odtworzenie dokładnie tego samego parsera,
# który znajduje się w preprocessing.py
df["budget_num_check"] = df["budget"].apply(parse_money)

# Pokazanie największych wartości
large_budgets = (
    df.loc[
        df["budget_num_check"] >= 1_000_000_000,
        ["budget", "budget_num_check"]
    ]
    .sort_values(
        "budget_num_check",
        ascending=False
    )
)

print("\n=== EXTREME BUDGET VALUES ===\n")

print(large_budgets.to_string(index=False))

print(
    f"\nNumber of records >= 1 billion: "
    f"{len(large_budgets)}"
)