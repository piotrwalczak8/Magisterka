# Eksperyment: hybrydowa sieć neuronowa (embedding + cechy tabelaryczne) z walidacją krzyżową.
# Dane tekstowe (aktorzy, opis) są zamieniane na embeddingi (BERT/SBERT),
# a dane tabelaryczne są kodowane (one-hot) i skalowane.
# W każdym foldzie CV scaling wykonywany jest tylko na zbiorze treningowym (brak data leakage).
# Następnie embeddingi i cechy tabelaryczne są łączone w jeden wektor wejściowy do MLP.
# Model oceniany jest przy użyciu 5-fold Stratified Cross-Validation.


import pandas as pd
import numpy as np

from embeddings.embedder import embed_texts
from preprocessing.preprocessing import (
    drop_missing_target,
    preprocess_common
)

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from models.neural_network_bert import build_nn_bert_model


# ======================
# LOAD DATA
# ======================
print("\n[1/6] Loading data...")
df = pd.read_csv("data/train.csv")

df = drop_missing_target(df, "popularity")

# ======================
# PREPROCESSING
# ======================
print("[2/6] Preprocessing...")
df, _ = preprocess_common(df, df.copy())

categorical_cols = [
    "genre_cat",
    "country_cat",
    "language_cat",
    "duration_cat",
    "director_cat",
    "secondary_director_cat",
    "writer_cat",
    "production_company_cat"
]

numerical_cols = [
    "top_actor_count",
    "genre_count",
    "budget_num",
    #"usa_income",
    #"world_income",
    "actor_popularity_mean",
    "actor_popularity_max",
    "actor_popularity_count",
    "actor_count",
    "has_budget"
]

X_tabular = df[categorical_cols + numerical_cols]
X_tabular = pd.get_dummies(X_tabular).fillna(0)

# ======================
# EMBEDDINGS (RAZ!)
# ======================
print("[3/6] Generating embeddings...")

df["actors_text"] = df["actors"].fillna("")
df["description_text"] = df["description"].fillna("")

X_actors = embed_texts(df["actors_text"].tolist())
X_desc = embed_texts(df["description_text"].tolist())

# ======================
# TARGET
# ======================
y = df["popularity"].map({
    "popular": 1,
    "unpopular": 0
}).values

# ======================
# CROSS VALIDATION
# ======================
print("[4/6] Cross-validation...")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

acc_scores = []
prec_scores = []
rec_scores = []
f1_scores = []

fold = 1

for train_idx, val_idx in skf.split(X_tabular, y):

    print(f"\n--- Fold {fold} ---")

    # split
    X_tab_train = X_tabular.iloc[train_idx]
    X_tab_val = X_tabular.iloc[val_idx]

    X_act_train = X_actors[train_idx]
    X_act_val = X_actors[val_idx]

    X_desc_train = X_desc[train_idx]
    X_desc_val = X_desc[val_idx]

    y_train = y[train_idx]
    y_val = y[val_idx]

    # scaling TYLKO na train
    scaler = StandardScaler()
    X_tab_train = scaler.fit_transform(X_tab_train)
    X_tab_val = scaler.transform(X_tab_val)

    # wzmocnienie tabular
    X_tab_train = X_tab_train * 2
    X_tab_val = X_tab_val * 2

    # concat
    X_train = np.hstack([X_act_train, X_desc_train, X_tab_train])
    X_val = np.hstack([X_act_val, X_desc_val, X_tab_val])

    # model
    model = build_nn_bert_model()
    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    train_acc = accuracy_score(y_train, y_train_pred)
    print(f"Train accuracy: {train_acc:.4f}")

    # pred
    y_pred = model.predict(X_val)

    # metrics
    acc = accuracy_score(y_val, y_pred)
    prec = precision_score(y_val, y_pred)
    rec = recall_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred)

    print(f"Accuracy: {acc:.4f}")

    acc_scores.append(acc)
    prec_scores.append(prec)
    rec_scores.append(rec)
    f1_scores.append(f1)

    fold += 1

# ======================
# FINAL RESULTS
# ======================
print("\n=== CROSS-VALIDATION RESULTS ===")

print(f"Accuracy:  {np.mean(acc_scores):.4f}")
print(f"Precision: {np.mean(prec_scores):.4f}")
print(f"Recall:    {np.mean(rec_scores):.4f}")
print(f"F1:        {np.mean(f1_scores):.4f}")