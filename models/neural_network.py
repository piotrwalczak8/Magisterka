from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_neural_network_model(categorical_cols, numerical_cols):
    """
    Buduje pipeline sieci neuronowej (MLP)
    """

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", StandardScaler(), numerical_cols)
        ]
    )

    classifier = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        batch_size=1024,
        max_iter=100,
        early_stopping=True,
        alpha=0.0005,
        random_state=42,
        verbose=False,
        learning_rate_init=0.002
    )

    model = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("classifier", classifier)
        ]
    )

    return model
