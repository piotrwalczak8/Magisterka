from sklearn.model_selection import StratifiedKFold


N_SPLITS = 5
RANDOM_STATE = 42


def get_cv():
    return StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )