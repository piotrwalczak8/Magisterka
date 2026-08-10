# ============================================================
# FEATURE ENGINEERING OPARTY NA OBSADZIE FILMU
# ============================================================
#
# Kod generuje nowe cechy opisujące skład aktorski filmu.
#
# Działanie:
#
# 1. Na podstawie zbioru treningowego wybierani są
#    najczęściej występujący aktorzy (TOP-N).
#
# 2. Dla każdego topowego aktora tworzona jest osobna
#    cecha binarna (one-hot encoding):
#
#       actor_Tom_Hanks
#       actor_Brad_Pitt
#       actor_Leonardo_DiCaprio
#
#    Wartość:
#       1 -> aktor występuje w filmie
#       0 -> aktor nie występuje
#
# 3. Tworzona jest cecha:
#
#       top_actor_count
#
#    określająca ilu aktorów z grupy TOP-N
#    występuje w danym filmie.
#
# 4. Tworzona jest również cecha:
#
#       actor_count
#
#    określająca całkowitą liczbę aktorów w obsadzie.
#
# Dzięki temu model może analizować:
# - wpływ konkretnych znanych aktorów,
# - siłę obsady filmu,
# - zależność między popularnością obsady
#   a popularnością filmu.
#
# Lista TOP aktorów budowana jest wyłącznie na train_df,
# aby uniknąć data leakage.
# ============================================================



import pandas as pd


# ======================
# LICZBA AKTORÓW
# ======================
def actor_count(x):
    if pd.isna(x):
        return 0
    return len([a.strip() for a in str(x).split(",") if a.strip()])




# ======================
# TOP AKTORZY
# ======================
def get_top_actors(train_df, top_n=50):
    all_actors = train_df["actors"].dropna().str.split(",")
    all_actors = all_actors.explode().str.strip()

    top_actors = all_actors.value_counts().nlargest(top_n).index
    return list(top_actors)


def add_actor_features(df, top_actors):
    actor_lists = df["actors"].fillna("").str.split(",")

    for actor in top_actors:
        clean_name = actor.replace(" ", "_")

        df[f"actor_{clean_name}"] = actor_lists.apply(
            lambda x: int(actor in [a.strip() for a in x])
        )

    return df


# ======================
# LICZBA TOP AKTORÓW
# ======================
def top_actor_count(actor_list, top_actors):
    if pd.isna(actor_list):
        return 0

    actors = [a.strip() for a in actor_list.split(",")]
    return sum(a in top_actors for a in actors)


# ======================
# GŁÓWNY BLOK AKTORÓW
# ======================
def add_actor_block(train_df, test_df, top_n=50):
    """
    Dodaje wszystkie cechy związane z aktorami:
    - one-hot dla top aktorów
    - liczba top aktorów
    - liczba aktorów ogółem
    """

    # wybór top aktorów tylko na train
    top_actors = get_top_actors(train_df, top_n)

    # one-hot encoding aktorów
    train_df = add_actor_features(train_df, top_actors)
    test_df = add_actor_features(test_df, top_actors)

    # liczba top aktorów w filmie
    train_df["top_actor_count"] = train_df["actors"].apply(
        lambda x: top_actor_count(x, top_actors)
    )
    test_df["top_actor_count"] = test_df["actors"].apply(
        lambda x: top_actor_count(x, top_actors)
    )

    # liczba aktorów ogółem
    train_df["actor_count"] = train_df["actors"].apply(actor_count)
    test_df["actor_count"] = test_df["actors"].apply(actor_count)

    return train_df, test_df