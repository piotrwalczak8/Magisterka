import pandas as pd
from bisect import bisect_left, bisect_right


def _parse_actors(actor_string):
    """
    Zwraca listę aktorów występujących w filmie.
    """
    if pd.isna(actor_string):
        return []

    return [
        actor.strip()
        for actor in str(actor_string).split(",")
        if actor.strip()
    ]


def _build_actor_history(train_df):
    """
    Buduje historię filmów dla każdego aktora.

    Zwracamy słownik:
        actor -> lista (year, is_popular)

    Dane pochodzą wyłącznie z train_df.
    """
    df = train_df.copy()

    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df = df.dropna(subset=["year"])

    df["is_popular"] = (
        df["popularity"] == "popular"
    ).astype(int)

    history = {}

    for _, row in df.iterrows():
        year = int(row["year"])
        is_popular = int(row["is_popular"])

        for actor in _parse_actors(row["actors"]):
            history.setdefault(actor, []).append(
                (year, is_popular)
            )

    # Sortowanie chronologiczne historii każdego aktora
    for actor in history:
        history[actor].sort(key=lambda x: x[0])

    return history


def _actor_is_recently_popular(
    actor,
    movie_year,
    actor_history,
    years_window=10,
    min_popular_movies=3
):
    """
    Sprawdza, czy aktor miał co najmniej min_popular_movies
    popularnych filmów w okresie 10 lat poprzedzających
    analizowany film.

    Zakres:
        movie_year - years_window <= year < movie_year

    Czyli dla filmu z 2018:
        2008 <= year < 2018
    """

    if pd.isna(movie_year):
        return 0

    movie_year = int(movie_year)

    history = actor_history.get(actor, [])

    if not history:
        return 0

    start_year = movie_year - years_window
    end_year = movie_year

    years = [item[0] for item in history]

    left = bisect_left(years, start_year)
    right = bisect_left(years, end_year)

    recent_history = history[left:right]

    popular_movies = sum(
        is_popular
        for _, is_popular in recent_history
    )

    return int(popular_movies >= min_popular_movies)


def add_historical_actor_popularity_features(
    df,
    history_df,
    years_window=10,
    min_popular_movies=3
):
    """
    Dodaje historyczne cechy popularności aktorów.

    Dla każdego filmu sprawdzamy każdego z pierwszych 5 aktorów
    i określamy, czy miał on co najmniej 3 popularne filmy
    w ciągu 10 lat poprzedzających rok analizowanego filmu.

    WAŻNE:
    - history_df jest jedynym źródłem informacji o targetach,
    - history_df powinien być TRAIN FOLDEM,
    - dla każdego filmu wykorzystywane są wyłącznie wcześniejsze lata,
    - target analizowanego filmu nigdy nie jest wykorzystywany.
    """

    df = df.copy()

    actor_history = _build_actor_history(history_df)

    actor_columns = [
        "actor_1_popular_10y_3",
        "actor_2_popular_10y_3",
        "actor_3_popular_10y_3",
        "actor_4_popular_10y_3",
        "actor_5_popular_10y_3",
    ]

    for col in actor_columns:
        df[col] = 0

    for idx, row in df.iterrows():

        movie_year = row["year"]

        actors = _parse_actors(row["actors"])

        actors = actors[:5]

        flags = []

        for actor in actors:
            flag = _actor_is_recently_popular(
                actor=actor,
                movie_year=movie_year,
                actor_history=actor_history,
                years_window=years_window,
                min_popular_movies=min_popular_movies
            )

            flags.append(flag)

        for position, flag in enumerate(flags):
            df.loc[
                idx,
                actor_columns[position]
            ] = flag

    # Liczba głównych aktorów spełniających warunek
    df["popular_actor_10y_3_count"] = (
        df[actor_columns].sum(axis=1)
    )

    return df