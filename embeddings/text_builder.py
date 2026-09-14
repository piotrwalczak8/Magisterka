import pandas as pd


# ============================================================
# DESCRIPTION REPRESENTATION
# ============================================================

def build_description_text(row):
    """
    Builds a raw textual representation based only on the
    movie description.

    This representation is intended for SBERT.
    """

    description = row.get("description", "")

    if pd.isna(description):
        description = ""

    return str(description).strip()


# ============================================================
# METADATA + PEOPLE REPRESENTATION
# ============================================================

def build_metadata_text(row):
    """
    Builds a raw textual representation based on movie
    metadata and people-related information.

    No feature engineering is performed here.
    Only raw dataset columns are used.

    Included columns:
        - genre
        - country
        - language
        - director
        - writer
        - production_company
        - actors

    This representation is intended for SBERT.
    """

    fields = [
        ("genre", row.get("genre", "")),
        ("country", row.get("country", "")),
        ("language", row.get("language", "")),
        ("director", row.get("director", "")),
        ("writer", row.get("writer", "")),
        ("production_company", row.get("production_company", "")),
        ("actors", row.get("actors", "")),
    ]

    parts = []

    for field_name, value in fields:

        if pd.isna(value):
            value = ""

        value = str(value).strip()

        if value:
            parts.append(
                f"{field_name}: {value}"
            )

    return " | ".join(parts)


# ============================================================
# OPTIONAL DATAFRAME HELPERS
# ============================================================

def build_description_texts(df):
    """
    Builds description representations for all rows
    in a DataFrame.
    """

    return [
        build_description_text(row)
        for _, row in df.iterrows()
    ]


def build_metadata_texts(df):
    """
    Builds metadata + people representations for all rows
    in a DataFrame.
    """

    return [
        build_metadata_text(row)
        for _, row in df.iterrows()
    ]


# ============================================================
# FULL RECORD REPRESENTATION
# ============================================================

def build_full_text(row):
    """
    Builds a single raw textual representation of a movie
    for the standalone SBERT + neural network experiment.

    Only raw dataset columns are used.
    No feature engineering is performed.

    Included columns:
        - genre
        - country
        - language
        - duration
        - director
        - writer
        - production_company
        - actors
        - description

    The title is intentionally excluded so that the experiment
    uses the same raw information scope as the other classifiers.
    """

    fields = [
        ("genre", row.get("genre", "")),
        ("country", row.get("country", "")),
        ("language", row.get("language", "")),
        ("duration", row.get("duration", "")),
        ("director", row.get("director", "")),
        ("writer", row.get("writer", "")),
        ("production_company", row.get("production_company", "")),
        ("actors", row.get("actors", "")),
        ("description", row.get("description", "")),
    ]

    parts = []

    for field_name, value in fields:

        if pd.isna(value):
            value = ""

        value = str(value).strip()

        if value:
            parts.append(
                f"{field_name}: {value}"
            )

    return " | ".join(parts)