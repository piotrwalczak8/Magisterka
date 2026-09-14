import pandas as pd
import re

from preprocessing.actor_popularity_feature import (
    add_historical_actor_popularity_features
)

from preprocessing.actor_features import (
    get_top_actors,
    top_actor_count,
    actor_count
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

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



def preprocess_deterministic(df):
    df = df.copy()

    # Kategorie podstawowych cech tekstowych
    for col in ["genre", "director", "writer", "country", "language"]:
        df[f"{col}_cat"] = df[col].apply(first_value)

    # Drugi reżyser
    df["secondary_director_cat"] = df["director"].apply(second_value)

    # Długość filmu
    df["duration_cat"] = df["duration"].apply(duration_category_5)

    # Rok
    df["year"] = pd.to_numeric(df["year"], errors="coerce")

    # Liczba gatunków
    df["genre_count"] = df["genre"].apply(genre_count)

    # Production company
    df["production_company_cat"] = (
        df["production_company"]
        .fillna("unknown")
        .astype(str)
        .str.strip()
    )

    # Dane finansowe
    df["usa_income"] = df["usa_gross_income"].apply(parse_money)
    df["world_income"] = df["worlwide_gross_income"].apply(parse_money)
    df["budget_num"] = df["budget"].apply(parse_money)

    # Informacja o obecności budżetu
    df["has_budget"] = df["budget"].notna().astype(int)

    # Pozycje aktorów
    df, _ = add_actor_position_features(
        df,
        df.copy(),
        n_actors=5
    )

    return df





def fit_preprocessor(train_df):
    train_df = preprocess_deterministic(train_df)

    # Mediana roku uczona WYŁĄCZNIE na train foldzie
    year_median = train_df["year"].median()

    # Kategorie ograniczane do TOP 50
    category_limits = {}

    for col in [
        "director_cat",
        "secondary_director_cat",
        "writer_cat",
        "production_company_cat",
        "actor_1_cat",
        "actor_2_cat",
        "actor_3_cat",
        "actor_4_cat",
        "actor_5_cat",
    ]:
        category_limits[col] = (
            train_df[col]
            .value_counts()
            .nlargest(50)
            .index
            .tolist()
        )

    # TOP 50 aktorów ustalane wyłącznie na train foldzie
    top_actors = get_top_actors(
        train_df,
        top_n=50
    )

    return {
        "year_median": year_median,
        "category_limits": category_limits,
        "top_actors": top_actors
    }




def transform_preprocessor(df, params, history_df):
    df = preprocess_deterministic(df)

    # Uzupełnienie brakującego roku
    df["year"] = df["year"].fillna(
        params["year_median"]
    )

    # Tworzenie year_cat
    df["year_cat"] = df["year"].apply(year_bucket)

    # Ograniczenie rzadkich kategorii
    for col, top_values in params["category_limits"].items():
        df[col] = df[col].where(
            df[col].isin(top_values),
            "other"
        )

    # Historyczna popularność aktorów
    df = add_historical_actor_popularity_features(
        df=df,
        history_df=history_df,
        years_window=10,
        min_popular_movies=3
    )

        # Liczba aktorów z TOP 50
    df["top_actor_count"] = df["actors"].apply(
        lambda x: top_actor_count(
            x,
            params["top_actors"]
        )
    )

    # Łączna liczba aktorów
    df["actor_count"] = df["actors"].apply(
        actor_count
    )

    return df