Cechy użyte w modelach:

**Cechy kategoryczne**
- genre_cat – główny gatunek filmu (pierwsza wartość z listy gatunków).
- country_cat – kraj produkcji filmu (pierwsza wartość z listy krajów).
- language_cat – główny język filmu (pierwsza wartość z listy języków).
- duration_cat – kategoria długości filmu (np. short, medium, long) na podstawie czasu trwania.
- director_cat – główny reżyser filmu (pierwsza osoba z listy).
- secondary_director_cat – drugi reżyser filmu, jeśli istnieje.
- writer_cat – główny scenarzysta filmu (pierwsza osoba z listy).
- production_company_cat – firma produkcyjna odpowiedzialna za film.
- actor_1/2/3/4/5_cat - kategorie odpowiadające kolejnym aktorom z listy obsady (od głównej roli do dalszych planów)


**Cechy numeryczne**
- top_actor_count – liczba aktorów z listy najczęściej występujących (top N) w danym filmie.
- genre_count – liczba gatunków przypisanych do filmu.
- budget_num – budżet filmu przekształcony do wartości liczbowej.
~~- usa_income – przychód filmu w USA przekształcony do wartości liczbowej.~~
~~- world_income – globalny przychód filmu przekształcony do wartości liczbowej.~~
- actor_popularity_mean – średnia popularność aktorów w filmie na podstawie ich wcześniejszych produkcji.
- actor_popularity_max – maksymalna popularność spośród aktorów występujących w filmie.
- actor_popularity_count – liczba aktorów, dla których można było obliczyć wskaźnik popularności.
- actor_count – całkowita liczba aktorów występujących w filmie.

**Plan analizy klasyfikatorów - selekcja cech**
- WSPÓLNY FEATURE SET - jeden zestaw cech podłączam do każdego klasyfikatora i patrzę co wychodzi (dla cn2 zrobić semantycznie dopasowany feature set)
- MODEL-SPECIFIC OPTIMIZATION - pokazać jak zmiana selekcji i rodzaju cech wpływa na wynik