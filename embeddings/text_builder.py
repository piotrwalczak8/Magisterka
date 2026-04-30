def build_full_text(row):
    parts = []

    if row.get("title"):
        parts.append(f"title: {row['title']}")

    if row.get("genre"):
        parts.append(f"genre: {row['genre']}")

    if row.get("actors"):
        parts.append(f"actors: {row['actors']}")

    if row.get("director"):
        parts.append(f"director: {row['director']}")

    if row.get("description"):
        parts.append(f"description: {row['description']}")

    if row.get("country"):
        parts.append(f"country: {row['country']}")

    if row.get("language"):
        parts.append(f"language: {row['language']}")

    return " | ".join(parts)