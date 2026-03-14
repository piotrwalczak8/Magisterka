from sklearn.model_selection import cross_val_score
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score

def evaluate_model(model, X, y, cv=5):
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, pos_label="popular"),
        "recall": make_scorer(recall_score, pos_label="popular"),
        "f1": make_scorer(f1_score, pos_label="popular")
    }

    results = {}
    for name, scorer in scoring.items():
        scores = cross_val_score(model, X, y, cv=cv, scoring=scorer)
        results[name] = scores.mean()

    return results
