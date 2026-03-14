## PDMGR | Wstępne zastosowanie klasyfikatorów

---
### Wielkość zbiorów danych
- Zbiór treningowy: 65 846 obserwacji, 18 cech
- Zbiór testowy: 20 000 obserwacji, 17 cech (bez zmiennej docelowej)

### Rozkład zmiennej docelowej
- Klasa `popular`: ok. 55.3%
- Klasa `unpopular`: ok. 44.7%

### Wszystkie cechy w zbiorze:
- title_index
- title
- original_title
- **year**
- date_published
- **genre**
- **duration**
- **country**
- **language**
- director
- writer
- production_company
- actors
- description
- budget
- usa_gross_income
- worlwide_gross_income
- **popularity**

### Zastosowane cechy numeryczne
- `year` (rok produkcji):
  - zakres: 1894–2020
  - mediana: 2003
  - dominują filmy wyprodukowane po 1980 roku
- `duration` (czas trwania filmu):
  - średnia: ok. 100 minuts
  - mediana: 96 minut
  - większość filmów mieści się w przedziale 80–110 minut
  - obecne są wartości odstające (filmy bardzo długie)

### Zastosowane cechy kategoryczne
Wiele filmów ma przypisane po kilka z każdej:
- `genre`:
  - zastosowano uproszczenie do pierwszego (dominującego) gatunku
- `country`:
  - bardzo wysoka liczba unikalnych wartości (ponad 4000)
- `language`:
  - bardzo wysoka liczba unikalnych wartości (ponad 3600)


---

### Zastosowane cechy (w obu eksperymentach)
- Cechy kategoryczne (One-Hot Encoding):
  - `genre_cat` (pierwszy z wymienionych)
  - `country`
  - `language`
  - `duration_cat` (very short, short, medium, long, very long)
- Cecha numeryczna:
  - `year`
    - Naiwny Bayes: przekazana bez skalowania
    - Sieć neuronowa: standaryzowana (StandardScaler)


---

## Eksperyment 1: Naiwny Bayes (baseline)

### Model i parametry
- Model: Multinomial Naive Bayes
- Preprocessing:
  - OneHotEncoder dla cech kategorycznych
  - cecha `year` przekazana bezpośrednio
- Walidacja: cross-validation (cv = 5)

### Co zrobił model
- Traktował cechy jako niezależne
- Estymował prawdopodobieństwa klas na podstawie częstości wystąpień
- Posłużył jako szybki i prosty model bazowy (baseline)

### Wyniki
- Accuracy: 0.6614
- Precision: 0.7016
- Recall: 0.6754
- F1-score: 0.6882
- czas: 0.13 sekundy

---

## Eksperyment 2: Sieć neuronowa (MLPClassifier)

### Model i parametry
- Model: MLPClassifier (sklearn)
- Architektura: 2 warstwy ukryte (64, 32)
- Funkcja aktywacji: ReLU
- Optymalizator: Adam
- Maksymalna liczba iteracji: 200
- random_state: 42
- Preprocessing:
  - OneHotEncoder dla cech kategorycznych
  - StandardScaler dla cechy `year`
- Walidacja: cross-validation (cv = 2)

### Co zrobił model
- Nauczył się nieliniowych zależności pomiędzy cechami
- Automatycznie połączył informacje z wielu cech jednocześnie
- Osiągnął lepsze dopasowanie kosztem większej złożoności obliczeniowej

### Wyniki
- Accuracy: 0.7012
- Precision: 0.7293
- Recall: 0.7318
- F1-score: 0.7304
- czas: ok. 18,6 minuty
---

## Eksperyment 3 (MED): CN2 – klasyfikator regułowy

### Model i parametry
- Model: CN2Learner (Orange)
- Typ modelu: klasyfikator regułowy
- Strategia uczenia: indukcja reguł typu IF–THEN
- Parametry:
  - beam_width: 20
  - min_coverage: 20
- Dane:
  - losowa próbka zbioru treningowego (8000 obserwacji)
- Preprocessing:
  - pełna dyskretyzacja cech wejściowych
  - `year` → 3 kwantyle (old, mid, new)
  - `duration` → 5 kategorii długości filmu
  - `genre`, `language`, `country` → pierwszy (dominujący) element
- Walidacja: cross-validation (cv = 5)

### Co zrobił model
- Generował reguły decyzyjne typu IF–THEN
- Uczył się prostych, interpretowalnych zależności między cechami
- Faworyzował reguły obejmujące większą liczbę obserwacji

### Wyniki
- Accuracy: 0.6577
- Precision: 0.6564
- Recall: 0.6577
- F1-score: 0.6563
- czas: 34.64 sekundy

## Eksperyment 4 (MED): Drzewo decyzyjne

### Model i parametry
- Model: DecisionTreeClassifier (sklearn)
- Typ modelu: klasyfikator drzewiasty
- Kryterium podziału: entropy (Information Gain)
- Parametry:
  - min_samples_leaf: 50
  - random_state: 42
- Preprocessing:
  - OneHotEncoder dla cech kategorycznych
  - cecha `year` przekazana bez skalowania
- Walidacja: cross-validation (cv = 5)


### Co zrobił model
- Budował hierarchię decyzji w postaci drzewa
- Automatycznie wybierał najbardziej informacyjne cechy
- Ograniczał przeuczenie poprzez minimalną liczebność liścia

### Wyniki
- Accuracy: 0.7152
- Precision: 0.7271
- Recall: 0.7770
- F1-score: 0.7512
- czas: 0.6266


## Porównanie wyników

| Model            | Accuracy | Precision | Recall | F1-score | Czas treningu |
|------------------|----------|-----------|--------|----------|---------------|
| Drzewo decyzyjne | 0.7152   | 0.7271    | 0.7770 | 0.7512   | 0.63 sek      |
| Sieć neuronowa   | 0.7012   | 0.7293    | 0.7318 | 0.7304   | 18,6 min      |
| CN2              | 0.6745   | 0.6730    | 0.6745 | 0.6727   | 34.64 sek     |
| Naiwny Bayes     | 0.6614   | 0.7016    | 0.6754 | 0.6882   | 0.13 sek      |




---

## Wnioski
- Naiwny Bayes stanowi solidny i szybki model bazowy, osiągając przyzwoite wyniki przy minimalnej złożoności.
- Sieć neuronowa uzyskała wyraźnie lepsze wyniki we wszystkich metrykach, co wskazuje na zdolność do modelowania bardziej złożonych zależności w danych.
- Poprawa jakości predykcji uzyskana przez sieć neuronową odbywa się kosztem większego czasu trenowania i większej złożoności modelu.
- Oba modele zostały porównane w sposób uczciwy, przy identycznym zestawie cech i spójnym preprocessingu.

## Dalsze kierunki rozwoju projektu (siec neuronowa i bayes)

- **Implementacja Gradient Boosting i Random Forest**

- **Rozszerzenie zestawu cech / Zmiana zbioru danych** - Dodanie dodatkowych informacji opisujących filmy, takich jak liczba głosów użytkowników, oceny widzów lub budżet produkcji, jeśli dane te są dostępne w sieci.

- **Optymalizacja hiperparametrów modeli** - np. liczby neuronów, liczby warstw, parametrów regularyzacji

- **Zastosowanie mechanizmów regularyzacji**  
  - **Regularyzacja wag (L2 penalty)**  
    Włączenie regularyzacji L2 poprzez parametr `alpha`, który ogranicza wzrost wartości wag sieci.  
    Przykładowe wartości do analizy: `alpha = 1e-4`, `1e-3`, `1e-2`.
 danych treningow
  - **Wczesne zatrzymanie (early stopping)**  
    Automatyczne przerwanie procesu uczenia w momencie, gdy jakość modelu na zbiorze walidacyjnym przestaje się poprawiać.  
    To ograniczy nadmiernemu dopasowaniu modelu doych.

  - **Ograniczenie złożoności architektury**  
    Zmniejszenie liczby warstw ukrytych lub neuronów w warstwach w celu redukcji pojemności modelu i poprawy jego zdolności uogólniania.

  - **Kontrola liczby iteracji uczenia**  
    Ustawienie rozsądnej maksymalnej liczby iteracji (`max_iter`) ogranicza nadmierne dopasowanie modelu przy braku poprawy jakości predykcji.