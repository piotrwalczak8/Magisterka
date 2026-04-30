from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder


def build_decision_tree_model(categorical_cols, numerical_cols):
    """
    Buduje pipeline drzewa decyzyjnego:
    preprocessing + klasyfikator
    """

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", "passthrough", numerical_cols)
        ]
    )

    classifier = DecisionTreeClassifier(
        criterion="entropy",       # Information Gain
        min_samples_leaf=100,
        #min_samples_split=200,
        max_depth=12,
        #class_weight="balanced",
        random_state=42
    )

    model = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("classifier", classifier)
        ]
    )

    return model
