from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder


def build_naive_bayes_model(categorical_cols, numerical_cols):
    """
    Buduje pipeline Naiwnego Klasyfikatora Bayesa:
    preprocessing + klasyfikator
    """

    # OneHot → wymagane dla MultinomialNB
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", "passthrough", numerical_cols)
        ]
    )

    classifier = MultinomialNB()

    model = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("classifier", classifier)
        ]
    )

    return model
