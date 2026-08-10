# ============================================================
# FEATURE ENGINEERING OPARTY NA POPULARNOŚCI AKTORÓW
# ============================================================
#
# Kod oblicza statystyki popularności aktorów na podstawie
# danych treningowych, a następnie generuje nowe cechy
# opisujące siłę obsady filmu.
#
# Działanie:
#
# 1. Kolumna "actors" zostaje rozbita tak,
#    aby każdy aktor posiadał osobny wiersz.
#
# 2. Dla każdego aktora liczona jest popularność:
#
#    actor_popularity =
#       liczba popularnych filmów /
#       liczba wszystkich filmów
#
# 3. Analiza uwzględnia:
#    - tylko filmy z ostatnich lat,
#    - tylko aktorów posiadających minimalną liczbę filmów.
#
# 4. Następnie dla każdego filmu wyliczane są nowe cechy:
#
#    actor_popularity_mean
#       -> średnia popularność aktorów w obsadzie
#
#    actor_popularity_max
#       -> popularność najbardziej znanego aktora
#
#    actor_popularity_count
#       -> liczba aktorów posiadających historię popularności
#
# Dzięki temu model może analizować:
# - jakość obsady,
# - obecność znanych aktorów,
# - wpływ popularności aktorów na sukces filmu.
#
# Feature engineering wykonywany jest wyłącznie na train_df,
# aby uniknąć data leakage.
# ============================================================



import pandas as pd


def _explode_actors(df):
    """
    Rozbija kolumnę actors na pojedyncze wiersze (1 aktor = 1 wiersz)
    """
    df = df.copy()

    df["actors_list"] = df["actors"].fillna("").apply(
        lambda x: [a.strip() for a in str(x).split(",") if a.strip()]
    )

    df = df.explode("actors_list")
    df = df.rename(columns={"actors_list": "actor"})

    return df


def compute_actor_popularity(train_df, years_window=10, min_movies=3):
    """
    Liczy popularność aktorów na podstawie train_df

    popularity = (# popularnych filmów) / (# wszystkich filmów)

    Uwzględnia tylko filmy z ostatnich `years_window` lat
    oraz aktorów z co najmniej `min_movies` filmami
    """

    df = train_df.copy()

    # upewnij się że year jest numeryczny
    df["year"] = pd.to_numeric(df["year"], errors="coerce")

    max_year = df["year"].max()
    min_year = max_year - years_window

    # filtr ostatnich lat
    df = df[df["year"] >= min_year]

    # rozbij aktorów
    df = _explode_actors(df)

    # oznacz popularne filmy
    df["is_popular"] = (df["popularity"] == "popular").astype(int)

    # agregacja
    stats = df.groupby("actor").agg(
        total_movies=("actor", "count"),
        popular_movies=("is_popular", "sum")
    )

    # filtr min liczby filmów
    stats = stats[stats["total_movies"] >= min_movies]

    # wskaźnik popularności
    stats["actor_popularity"] = (
        stats["popular_movies"] / stats["total_movies"]
    )

    # zwracamy jako dict
    return stats["actor_popularity"].to_dict()


def _get_actor_scores(actor_string, actor_popularity_dict):
    """
    Zwraca listę popularności aktorów dla jednego filmu
    """
    if pd.isna(actor_string):
        return []

    actors = [a.strip() for a in str(actor_string).split(",") if a.strip()]

    scores = [
        actor_popularity_dict[a]
        for a in actors
        if a in actor_popularity_dict
    ]

    return scores


def add_actor_popularity_features(df, actor_popularity_dict):
    """
    Dodaje cechy oparte na popularności aktorów do dataframe
    """

    df = df.copy()

    # lista wyników dla każdego filmu
    scores_list = df["actors"].apply(
        lambda x: _get_actor_scores(x, actor_popularity_dict)
    )

    # średnia popularność (ogólny poziom obsady)
    df["actor_popularity_mean"] = scores_list.apply(
        lambda x: sum(x) / len(x) if len(x) > 0 else 0
    )

    # max popularność (najsilniejszy aktor)
    df["actor_popularity_max"] = scores_list.apply(
        lambda x: max(x) if len(x) > 0 else 0
    )

    # liczba aktorów z historią
    df["actor_popularity_count"] = scores_list.apply(len)

    return df