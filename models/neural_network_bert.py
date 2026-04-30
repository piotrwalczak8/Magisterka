from sklearn.neural_network import MLPClassifier


def build_nn_bert_model():
    """
    Buduje MLP dla embeddingów (BERT / SBERT)
    """

    model = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        solver="adam",
        batch_size=512,
        max_iter=200,
        early_stopping=True,
        n_iter_no_change=15,
        learning_rate_init=0.001,
        alpha=0.001,
        random_state=42,
        verbose=True
    )

    return model