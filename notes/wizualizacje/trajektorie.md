# Ogólne

Wykres trajektorii, czyli wynik redukcji wymiarowości (do 2 wymiarów) historii wag.
Macierze wag z każdej warstwy są spłaszczane i zapisywane jako wiersze, tworzy to historię,
gdzie każdy wiersz to numer batcha.

Do wyboru są różne metody redukcji wymiarowości:
- PCA
- tSNE
- UMAP

Z dotychczasowych obserwacji wynika, że PCA chyba daje najlepsze wyniki, gdyż
zachowuje skalę i najlepiej widać nagłę zmianę kierunku przy dryfie nagłym.

# Na całą sieć

Tutaj wszystkie macierze wag są spłaszczone, a następnie łączone w 1 duży wektor.

# Na warstwe

Istnieje tablica zawierająca tyle elementów ile jest warstw, każdy kolejny
element tej tablicy to wagi dla n-tej warstwy. Wagi są tutaj również
spłaszczane, ale per layer (nie jeden duży wektor jak dla całej sieci).