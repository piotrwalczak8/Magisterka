def get_categorical_features():
    return [
        "genre_cat",
        "country_cat",
        "language_cat",
        "duration_cat",
        "director_cat",
        "secondary_director_cat",
        "writer_cat",
        "production_company_cat",
        "actor_1_cat",
        "actor_2_cat",
        "actor_3_cat",
        "actor_4_cat",
        "actor_5_cat"
    ]

def get_numerical_features():
    return [
        "top_actor_count",
        "genre_count",
        #"budget_num",
        "actor_1_popular_10y_3",
        "actor_2_popular_10y_3",
        "actor_3_popular_10y_3",
        "actor_4_popular_10y_3",
        "actor_5_popular_10y_3",
        "popular_actor_10y_3_count",
        "actor_count"
    ]

def get_actor_numerical_columns(df):

    return [
        c for c in df.columns
        if c.startswith("actor_")
        and df[c].dtype in ["int64", "float64"]
        and c not in [
            "actor_popularity_mean",
            "actor_popularity_max",
            "actor_popularity_count",
            "actor_count"
        ]
    ]


def get_full_feature_set(df):

    categorical_cols = get_categorical_features()

    numerical_cols = get_numerical_features()

    # actor_cols = get_actor_numerical_columns(df)

    # numerical_cols += actor_cols

    return categorical_cols, numerical_cols
