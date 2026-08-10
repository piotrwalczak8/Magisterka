import pandas as pd

PATH = "data/train.csv"
TARGET = "popularity"

df = pd.read_csv(PATH)

print("\n=== CSV DIAGNOSTICS ===")

# 1. Rozmiar
print("\n1. Shape:")
print(df.shape)

# 2. Kolumny
print("\n2. Columns:")
for i, col in enumerate(df.columns, 1):
    print(i, repr(col))

# 3. Liczba brakujących wartości
print("\n3. Missing target:")
print(df[TARGET].isna().sum())

# 4. Puste wartości
print("\n4. Empty target:")
print((df[TARGET].astype(str).str.strip() == "").sum())

# 5. Wartości targetu
print("\n5. Target distribution:")
print(df[TARGET].value_counts(dropna=False))

# 6. Typy danych
print("\n6. Data types:")
print(df.dtypes)

# 7. Liczba unikalnych wartości targetu
print("\n7. Unique target values:")
print(df[TARGET].unique())

# 8. Duplikaty
print("\n8. Duplicate rows:")
print(df.duplicated().sum())

# 9. Liczba pól w każdym rekordzie
print("\n9. Number of columns:")
print(len(df.columns))

# 10. Kilka przykładowych rekordów
print("\n10. First 3 rows:")
print(df.head(3).to_string())