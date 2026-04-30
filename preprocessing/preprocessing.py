import pandas as pd
import re

from preprocessing.actor_popularity_feature import (
    compute_actor_popularity,
    add_actor_popularity_features
)

from preprocessing.actor_features import add_actor_block

from preprocessing.actor_position_features import add_actor_position_features

# Czyszczenie targetu
def drop_missing_target(df, target="popularity"):
    return df.dropna(subset=[target])

# Kategorie długości filmu (5)
def duration_category_5(x):
    try:
        x = int(x)
        if x < 70:
            return "very_short"
        elif x < 90:
            return "short"
        elif x < 110:
            return "medium"
        elif x < 140:
            return "long"
        else:
            return "very_long"
    except:
        return "unknown"


def year_bucket(y):
    if y < 1980:
        return "old"
    elif y < 2000:
        return "classic"
    elif y < 2015:
        return "modern"
    else:
        return "recent"


def first_value(x):
    if pd.isna(x):
        return "unknown"

    parts = [p.strip() for p in str(x).split(",") if p.strip()]

    if len(parts) == 0:
        return "unknown"
    return parts[0]


def second_value(x):
    if pd.isna(x):
        return "unknown"

    parts = [p.strip() for p in str(x).split(",") if p.strip()]

    if len(parts) < 2:
        return "none"

    return parts[1]


# funkcja ograniczająca rzadkie kategorie
def limit_categories(train_df, test_df, column, top_n=50):
    top_values = train_df[column].value_counts().nlargest(top_n).index

    train_df[column] = train_df[column].where(
        train_df[column].isin(top_values),
        "other"
    )

    test_df[column] = test_df[column].where(
        test_df[column].isin(top_values),
        "other"
    )


def genre_count(x):
    if pd.isna(x):
        return 0
    return len(str(x).split(","))


#KASA
def parse_money(x):
    if pd.isna(x):
        return 0

    numbers = re.findall(r"\d+", str(x))

    if not numbers:
        return 0

    return int("".join(numbers))

############################################################################

# Preprocessing wspólny
def preprocess_common(train_df, test_df):

    for col in ["genre", "director", "writer", "country", "language"]:
        train_df[f"{col}_cat"] = train_df[col].apply(first_value)
        test_df[f"{col}_cat"] = test_df[col].apply(first_value)

    #second director
    train_df["secondary_director_cat"] = train_df["director"].apply(second_value)
    test_df["secondary_director_cat"] = test_df["director"].apply(second_value)

    # duration
    train_df["duration_cat"] = train_df["duration"].apply(duration_category_5)
    test_df["duration_cat"] = test_df["duration"].apply(duration_category_5)

    # year
    train_df["year"] = pd.to_numeric(train_df["year"], errors="coerce")
    test_df["year"] = pd.to_numeric(test_df["year"], errors="coerce")

    year_median = train_df["year"].median()
    train_df["year"] = train_df["year"].fillna(year_median)
    test_df["year"] = test_df["year"].fillna(year_median)

    train_df["year_cat"] = train_df["year"].apply(year_bucket)
    test_df["year_cat"] = test_df["year"].apply(year_bucket)

    # liczba gatunków
    train_df["genre_count"] = train_df["genre"].apply(genre_count)
    test_df["genre_count"] = test_df["genre"].apply(genre_count)

    # production company
    train_df["production_company_cat"] = (
        train_df["production_company"]
        .fillna("unknown")
        .astype(str)
        .str.strip()
    )

    test_df["production_company_cat"] = (
        test_df["production_company"]
        .fillna("unknown")
        .astype(str)
        .str.strip()
    )

    train_df, test_df = add_actor_position_features(train_df, test_df, n_actors=5)


    # ograniczenie rzadkich kategorii
    for col in [
        "director_cat",
        "secondary_director_cat", 
        "writer_cat", 
        "production_company_cat", 
        "actor_1_cat", 
        "actor_2_cat", 
        "actor_3_cat", 
        "actor_4_cat", 
        "actor_5_cat" ]:
        limit_categories(train_df, test_df, col, top_n=50)

    train_df["usa_income"] = train_df["usa_gross_income"].apply(parse_money)
    test_df["usa_income"] = test_df["usa_gross_income"].apply(parse_money)

    train_df["world_income"] = train_df["worlwide_gross_income"].apply(parse_money)
    test_df["world_income"] = test_df["worlwide_gross_income"].apply(parse_money)

    train_df["budget_num"] = train_df["budget"].apply(parse_money)
    test_df["budget_num"] = test_df["budget"].apply(parse_money)


    actor_popularity = compute_actor_popularity(train_df)
    train_df = add_actor_popularity_features(train_df, actor_popularity)
    test_df = add_actor_popularity_features(test_df, actor_popularity)

    train_df["has_budget"] = train_df["budget"].notna().astype(int)
    test_df["has_budget"] = test_df["budget"].notna().astype(int)

    train_df, test_df = add_actor_block(train_df, test_df)


    return train_df, test_df