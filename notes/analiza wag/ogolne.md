# Ogólne

Trzeba całkowicie poprawić Analyzer.py i Layer.py z WeightsAnalyzer.

- `Ważne: aktulanie per_net i per_layer analiza wag nie dziala razem. Trzeba
dodać możliwość używania tych dwóch naraz. Jakoś tak się dzieje, że pobierając
wagi za pomocą analizatora per_net wagi w mlp się zmieniają -_-`
- Usunąć te dziwne gettery metryk i ostatnich wartości metryk i zrobić to ładniej
- Poradzić coś na te initial_analize i ultra_initial_analize (Ich założeniem
było usunięcie tego nagłego spadku na początku [gdyż bez tego wagi w analizatorze są
domyślnie ustawiane na 0, co powooduje ogromną różnicę i wykres prędkości
jest nieczytelny, gdyż ma zbyt dużą skalę - na początu róznica wynosi 7-8 a
potem po 0.01 - 0.05])