import pandas as pd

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

# Pierwszy gatunek
def first_genre(x):
    if pd.isna(x):
        return "unknown"
    return str(x).split(",")[0].strip()

# Preprocessing wspólny
def preprocess_common(train_df, test_df):
    # country, language
    for col in ["country", "language"]:
        train_df[col] = train_df[col].fillna("unknown")
        test_df[col] = test_df[col].fillna("unknown")

    # duration
    train_df["duration_cat"] = train_df["duration"].apply(duration_category_5)
    test_df["duration_cat"] = test_df["duration"].apply(duration_category_5)

    # genre
    train_df["genre_cat"] = train_df["genre"].apply(first_genre)
    test_df["genre_cat"] = test_df["genre"].apply(first_genre)

    # year
    train_df["year"] = pd.to_numeric(train_df["year"], errors="coerce")
    test_df["year"] = pd.to_numeric(test_df["year"], errors="coerce")

    year_median = train_df["year"].median()
    train_df["year"] = train_df["year"].fillna(year_median)
    test_df["year"] = test_df["year"].fillna(year_median)

    return train_df, test_df
