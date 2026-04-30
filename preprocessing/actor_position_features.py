import pandas as pd


def get_nth_actor(x, n):
    """
    Zwraca n-tego aktora z listy (0-index).
    Jeśli brak → 'none', jeśli NaN → 'unknown'
    """
    if pd.isna(x):
        return "unknown"

    actors = [a.strip() for a in str(x).split(",") if a.strip()]

    if len(actors) > n:
        return actors[n]

    return "none"


def add_actor_position_features(train_df, test_df, n_actors=5):
    """
    Dodaje kolumny:
    actor_1_cat, actor_2_cat, ..., actor_n_cat
    """

    for i in range(n_actors):
        col_name = f"actor_{i+1}_cat"

        train_df[col_name] = train_df["actors"].apply(
            lambda x: get_nth_actor(x, i)
        )

        test_df[col_name] = test_df["actors"].apply(
            lambda x: get_nth_actor(x, i)
        )

    return train_df, test_df