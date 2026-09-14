import pandas as pd
import time
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from preprocessing.preprocessing import (
    drop_missing_target,
    fit_preprocessor,
    transform_preprocessor
)

from preprocessing.feature_selection import (
    get_full_feature_set
)

from evaluation.cross_validation import (
    get_cv
)

from models.cn2 import (
    build_cn2_model
)

import Orange


# ============================================================
# Configuration
# ============================================================

TRAIN_PATH = "data/train.csv"
TARGET = "popularity"
RULES_PATH = "results/cn2/cn2_rules.txt"

BEAM_WIDTH = 5
MIN_COVERAGE = 1000


# ============================================================
# CN2-specific discretization
# ============================================================

def discretize_for_cn2(df):
    """
    Convert numerical features into discrete categorical
    representations required by CN2.

    The bin boundaries are predefined and deterministic.
    They do not depend on the data distribution of a fold.
    """

    df = df.copy()

    # --------------------------------------------------------
    # top_actor_count
    # --------------------------------------------------------
    df["top_actor_count_cat"] = pd.cut(
        df["top_actor_count"],
        bins=[-1, 0, 1, 2, np.inf],
        labels=["0", "1", "2", "3+"]
    ).astype("object")

    df.loc[
        df["top_actor_count"].isna(),
        "top_actor_count_cat"
    ] = "unknown"


    # --------------------------------------------------------
    # genre_count
    # --------------------------------------------------------

    df["genre_count_cat"] = pd.cut(
        df["genre_count"],
        bins=[-np.inf, 1, 2, np.inf],
        labels=["1", "2", "3+"]
    ).astype("object")

    df.loc[
        df["genre_count"].isna(),
        "genre_count_cat"
    ] = "unknown"


    # --------------------------------------------------------
    # Actor popularity features
    #
    # These are binary features:
    # 0 = actor does not meet popularity criterion
    # 1 = actor meets popularity criterion
    # --------------------------------------------------------

    actor_popularity_features = [
        "actor_1_popular_10y_3",
        "actor_2_popular_10y_3",
        "actor_3_popular_10y_3",
        "actor_4_popular_10y_3",
        "actor_5_popular_10y_3"
    ]

    for col in actor_popularity_features:

        new_col = f"{col}_cat"

        df[new_col] = df[col].map(
            {
                0: "0",
                1: "1"
            }
        )

        df.loc[
            df[col].isna(),
            new_col
        ] = "unknown"


    # --------------------------------------------------------
    # Number of popular actors
    # --------------------------------------------------------

    df["popular_actor_10y_3_count_cat"] = pd.cut(
    df["popular_actor_10y_3_count"],
    bins=[-1, 0, 1, 2, np.inf],
    labels=["0", "1", "2", "3+"]
    ).astype("object")

    df.loc[
        df["popular_actor_10y_3_count"].isna(),
        "popular_actor_10y_3_count_cat"
    ] = "unknown"


    # --------------------------------------------------------
    # actor_count
    # --------------------------------------------------------

    df["actor_count_cat"] = pd.cut(
        df["actor_count"],
        bins=[0, 2, 4, 6, np.inf],
        labels=["1-2", "3-4", "5-6", "7+"]
    ).astype("object")

    df.loc[
        df["actor_count"].isna(),
        "actor_count_cat"
    ] = "unknown"


    return df


# ============================================================
# Prepare Orange Table
# ============================================================

def create_orange_table(
    df,
    feature_columns,
    target_column
):
    """
    Convert a pandas DataFrame into an Orange Table.

    All predictors are treated as discrete variables because
    CN2 works with discrete/categorical representations.
    """

    data = df[
        feature_columns + [target_column]
    ].copy()


    # --------------------------------------------------------
    # Ensure all feature values are strings
    # --------------------------------------------------------

    for col in feature_columns:

        data[col] = (
            data[col]
            .fillna("unknown")
            .astype(str)
        )


    # --------------------------------------------------------
    # Ensure target is string
    # --------------------------------------------------------

    data[target_column] = (
        data[target_column]
        .fillna("unknown")
        .astype(str)
    )


    # --------------------------------------------------------
    # Create Orange feature variables
    # --------------------------------------------------------

    features = []

    for col in feature_columns:

        values = (
            data[col]
            .dropna()
            .unique()
            .tolist()
        )

        values = [
            str(value)
            for value in values
        ]

        features.append(
            Orange.data.DiscreteVariable(
                col,
                values=values
            )
        )


    # --------------------------------------------------------
    # Create Orange target variable
    # --------------------------------------------------------

    target_values = (
        data[target_column]
        .dropna()
        .unique()
        .tolist()
    )

    target_values = [
        str(value)
        for value in target_values
    ]


    target = Orange.data.DiscreteVariable(
        target_column,
        values=target_values
    )


    # --------------------------------------------------------
    # Create Orange domain
    # --------------------------------------------------------

    domain = Orange.data.Domain(
        features,
        target
    )


    # --------------------------------------------------------
    # Create Orange Table
    # --------------------------------------------------------

    table = Orange.data.Table(
        domain,
        data.values.tolist()
    )


    return table


# ============================================================
# Convert Orange predictions to labels
# ============================================================

def orange_predictions_to_labels(
    classifier,
    table
):
    """
    Generate class labels for all rows in an Orange Table.
    """

    class_names = list(
        table.domain.class_var.values
    )

    predictions = []

    for row in table:

        prediction = classifier(row)

        prediction_index = int(
            prediction
        )

        predictions.append(
            class_names[prediction_index]
        )

    return predictions


# ============================================================
# Experiment start
# ============================================================

print(
    "\n=== CN2 EXPERIMENT START ===\n"
)


# ============================================================
# 1. Load dataset
# ============================================================

print(
    "[1/6] Loading dataset..."
)

train_df = pd.read_csv(
    TRAIN_PATH
)

print(
    f"    Train shape (raw): "
    f"{train_df.shape}"
)


# ============================================================
# 2. Remove records with missing target
# ============================================================

print(
    "\n[2/6] Removing records with missing target..."
)

train_df = drop_missing_target(
    train_df,
    TARGET
)

print(
    f"    Train shape after cleaning target: "
    f"{train_df.shape}"
)


# ============================================================
# 3. Prepare cross-validation
# ============================================================

print(
    "\n[3/6] Preparing cross-validation..."
)

y = train_df[TARGET]

cv = get_cv()

print(
    "    CV: 5-fold StratifiedKFold"
)

print(
    "    Random state: 42"
)


# ============================================================
# 4. Run cross-validation
# ============================================================

print(
    "\n[4/6] Running cross-validation..."
)

fold_results = []


oof_predictions = pd.Series(
    index=train_df.index,
    dtype="object"
)

with open(RULES_PATH, "w", encoding="utf-8") as f:
    f.write("CN2 RULES - 5-FOLD CROSS-VALIDATION\n")
    f.write("=" * 80 + "\n")
    f.write(f"Beam width: {BEAM_WIDTH}\n")
    f.write(f"Minimum coverage: {MIN_COVERAGE}\n")
    f.write("=" * 80 + "\n\n")


for fold, (train_idx, val_idx) in enumerate(
    cv.split(train_df, y),
    start=1
):

    print(
        f"\n--- Fold {fold}/5 ---"
    )

    fold_start = time.perf_counter()


    # --------------------------------------------------------
    # Split data
    # --------------------------------------------------------

    train_fold = train_df.iloc[
        train_idx
    ].copy()

    val_fold = train_df.iloc[
        val_idx
    ].copy()


    print(
        f"    Train size: "
        f"{len(train_fold)}"
    )

    print(
        f"    Validation size: "
        f"{len(val_fold)}"
    )


    # --------------------------------------------------------
    # Fit preprocessing ONLY on train fold
    # --------------------------------------------------------

    params = fit_preprocessor(
        train_fold
    )


    # --------------------------------------------------------
    # Transform train and validation
    #
    # Validation uses train_fold as history source.
    # This is especially important for actor popularity.
    # --------------------------------------------------------

    train_processed = transform_preprocessor(
        train_fold,
        params,
        history_df=train_fold
    )

    val_processed = transform_preprocessor(
        val_fold,
        params,
        history_df=train_fold
    )


    # --------------------------------------------------------
    # CN2-specific discretization
    #
    # The same deterministic bin boundaries are used for
    # train and validation.
    # --------------------------------------------------------

    train_processed = discretize_for_cn2(
        train_processed
    )

    val_processed = discretize_for_cn2(
        val_processed
    )


    # --------------------------------------------------------
    # Original categorical features
    # --------------------------------------------------------

    categorical_features = [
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


    # --------------------------------------------------------
    # Numerical features represented as categories
    # --------------------------------------------------------

    numerical_features_cat = [
        "top_actor_count_cat",
        "genre_count_cat",
        "actor_1_popular_10y_3_cat",
        "actor_2_popular_10y_3_cat",
        "actor_3_popular_10y_3_cat",
        "actor_4_popular_10y_3_cat",
        "actor_5_popular_10y_3_cat",
        "popular_actor_10y_3_count_cat",
        "actor_count_cat"
    ]


    # --------------------------------------------------------
    # Final CN2 feature set
    # --------------------------------------------------------

    feature_columns = (
        categorical_features +
        numerical_features_cat
    )


    print(
        f"    Number of features: "
        f"{len(feature_columns)}"
    )

    print(
        f"    Categorical features: "
        f"{categorical_features}"
    )

    print(
        f"    Discretized numerical features: "
        f"{numerical_features_cat}"
    )


    # --------------------------------------------------------
    # Prepare Orange Tables
    # --------------------------------------------------------

    train_table = create_orange_table(
        train_processed,
        feature_columns,
        TARGET
    )

    val_table = create_orange_table(
        val_processed,
        feature_columns,
        TARGET
    )


    # --------------------------------------------------------
    # Build CN2 learner
    # --------------------------------------------------------

    learner = build_cn2_model(
        beam_width=BEAM_WIDTH,
        min_covered_examples=MIN_COVERAGE
    )


    # --------------------------------------------------------
    # Train CN2
    # --------------------------------------------------------

    classifier = learner(
        train_table
    )

    rules = classifier.rule_list


    with open(RULES_PATH, "a", encoding="utf-8") as f:

        f.write("\n")
        f.write("=" * 80 + "\n")
        f.write(f"FOLD {fold}\n")
        f.write("=" * 80 + "\n\n")
        f.write(
            f"Number of rules: {len(rules)}\n\n"
        )
        for i, rule in enumerate(rules, start=1):
            # Coverage
            coverage_count = int(rule.covered_examples.sum())
            coverage_total = len(rule.covered_examples)
            coverage_pct = (
                coverage_count / coverage_total * 100
                if coverage_total > 0
                else 0.0
            )
            # Class distribution among covered examples
            curr_class_dist = rule.curr_class_dist
            class_values = train_table.domain.class_var.values
            f.write(f"Rule {i}:\n")
            f.write("-" * 80 + "\n")
            # Rule itself
            f.write(f"{rule}\n\n")
            # Coverage
            f.write(
                f"Coverage       : "
                f"{coverage_count} / {coverage_total} "
                f"({coverage_pct:.2f}%)\n"
            )
            # Rule complexity
            f.write(
                f"Rule length    : {rule.length}\n"
            )
            # Quality
            f.write(
                f"Quality        : {rule.quality:.6f}\n"
            )
            # Class distribution
            f.write("Class distribution:\n")

            for class_name, count in zip(class_values, curr_class_dist):
                f.write(
                    f"    {class_name}: {int(count)}\n"
                )
            # Probabilities
            f.write(
                f"Probabilities  : "
                f"{rule.probabilities.tolist()}\n"
            )
            f.write("\n")

    # --------------------------------------------------------
    # Validation prediction
    # --------------------------------------------------------

    y_pred = orange_predictions_to_labels(
        classifier,
        val_table
    )


    # --------------------------------------------------------
    # Store OOF predictions
    # --------------------------------------------------------

    oof_predictions.loc[
        val_fold.index
    ] = y_pred


    # --------------------------------------------------------
    # Fold metrics
    # --------------------------------------------------------

    y_val = val_fold[
        TARGET
    ].astype(str)


    accuracy = accuracy_score(
        y_val,
        y_pred
    )

    precision = precision_score(
        y_val,
        y_pred,
        pos_label="popular",
        zero_division=0
    )

    recall = recall_score(
        y_val,
        y_pred,
        pos_label="popular",
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        y_pred,
        pos_label="popular",
        zero_division=0
    )


    fold_results.append(
        {
            "fold": fold,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1
        }
    )


    # --------------------------------------------------------
    # Fold summary
    # --------------------------------------------------------

    fold_time = (
        time.perf_counter()
        - fold_start
    )


    print(
        f"    Accuracy : "
        f"{accuracy:.4f}"
    )

    print(
        f"    Precision: "
        f"{precision:.4f}"
    )

    print(
        f"    Recall   : "
        f"{recall:.4f}"
    )

    print(
        f"    F1       : "
        f"{f1:.4f}"
    )

    print(
        f"    Time     : "
        f"{fold_time:.4f} seconds"
    )


# ============================================================
# OOF prediction coverage
# ============================================================

print(
    "\nOOF prediction coverage:"
)

print(
    f"Predictions: "
    f"{oof_predictions.notna().sum()} / "
    f"{len(oof_predictions)}"
)


# ============================================================
# Prepare OOF data
# ============================================================

valid_oof = (
    oof_predictions.notna()
)


y_oof = train_df.loc[
    valid_oof,
    TARGET
].astype(str)


pred_oof = oof_predictions.loc[
    valid_oof
].astype(str)


# ============================================================
# OOF Confusion Matrix
# ============================================================

cm = confusion_matrix(
    y_oof,
    pred_oof,
    labels=[
        "unpopular",
        "popular"
    ]
)


print(
    "\n## OOF Confusion Matrix:\n"
)

print(
    "             Predicted"
)

print(
    "             unpopular  popular"
)

print(
    f"Actual unpopular   "
    f"{cm[0, 0]:6d}    "
    f"{cm[0, 1]:6d}"
)

print(
    f"Actual popular     "
    f"{cm[1, 0]:6d}    "
    f"{cm[1, 1]:6d}"
)


# ============================================================
# OOF Metrics
# ============================================================

oof_accuracy = accuracy_score(
    y_oof,
    pred_oof
)

oof_precision = precision_score(
    y_oof,
    pred_oof,
    pos_label="popular",
    zero_division=0
)

oof_recall = recall_score(
    y_oof,
    pred_oof,
    pos_label="popular",
    zero_division=0
)

oof_f1 = f1_score(
    y_oof,
    pred_oof,
    pos_label="popular",
    zero_division=0
)


print(
    "\n## OOF metrics:\n"
)

print(
    f"Accuracy : "
    f"{oof_accuracy:.4f}"
)

print(
    f"Precision: "
    f"{oof_precision:.4f}"
)

print(
    f"Recall   : "
    f"{oof_recall:.4f}"
)

print(
    f"F1       : "
    f"{oof_f1:.4f}"
)


# ============================================================
# 5. Aggregate cross-validation results
# ============================================================

print(
    "\n[5/6] Aggregating cross-validation results..."
)

results_df = pd.DataFrame(
    fold_results
)


print(
    "\n## Cross-validation results:\n"
)


for metric in [
    "accuracy",
    "precision",
    "recall",
    "f1"
]:

    mean = results_df[
        metric
    ].mean()

    std = results_df[
        metric
    ].std(
        ddof=1
    )

    print(
        f"{metric.capitalize():<10}: "
        f"{mean:.4f} ± {std:.4f}"
    )


# ============================================================
# 6. Final results
# ============================================================

print(
    "\n[6/6] Final results...\n"
)

print(
    "=== CN2 5-FOLD CV RESULTS ==="
)


for metric in [
    "accuracy",
    "precision",
    "recall",
    "f1"
]:

    mean = results_df[
        metric
    ].mean()

    std = results_df[
        metric
    ].std(
        ddof=1
    )

    print(
        f"{metric.capitalize():<10}: "
        f"{mean:.4f} ± {std:.4f}"
    )


print(
    f"\nCN2 parameters:"
)

print(
    f"    beam_width   = {BEAM_WIDTH}"
)

print(
    f"    min_coverage = {MIN_COVERAGE}"
)


print(
    "\n=== CN2 EXPERIMENT FINISHED ===\n"
)