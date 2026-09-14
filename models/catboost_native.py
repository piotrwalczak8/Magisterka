from catboost import CatBoostClassifier


def build_catboost_native_model(
    categorical_cols
):
    """
    Build CatBoost classifier using native categorical features.

    Categorical features are passed directly to CatBoost.
    No external OneHotEncoder is used.
    """

    model = CatBoostClassifier(
        iterations=500,
        depth=6,
        learning_rate=0.1,
        loss_function="Logloss",
        eval_metric="Accuracy",
        random_seed=42,
        verbose=False,
        cat_features=categorical_cols
    )

    return model