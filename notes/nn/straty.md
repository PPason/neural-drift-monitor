# Funkcje straty

Dla każdej funkcji poniżej widać, że jest wersja z $\sum$. Natomiast dla pochodnej
nie ma sumy. Wynikiem tego (L) jest liczba - wartość funkcji
straty, taka miara ogólna - średnia błędu całego batcha.
Pochodna potrzebna jest do backpropu, gdzie chcemy
macierz o wymiarach (wielkosc batcha) x 1, a nie liczbe. Tutaj ważny
jest błąd dla konkretnej próbki w batchu. JEDNAK pozostaje
fragemnt $\frac{1}{N}$. W teorii jest to poprawne, lecz trzeba pamiętać, by
potem w backpropie nie dzielić już przez N. Można też to usunąć i 
dzielić przez batch_size (N) w backropie.

W teorii też widać, ze w pochodnej nie ma indeksu $i$. Jest to spowodowane
tym, że $y_{pred}$ i $y$ to wektory, które w sobie zawierają wartości 
poindeksowane.

Można by było liczyć pochodną dla każdego $y_{pred}$, tzn.

$$
\frac{\partial L}{\partial y_{pred_1}} = \frac{2}{N}(y_{pred_1} - y_1)
$$

$$
\frac{\partial L}{\partial y_{pred_2}} = \frac{2}{N}(y_{pred_2} - y_2)
$$

$$
\frac{\partial L}{\partial y_{pred_3}} = \frac{2}{N}(y_{pred_3} - y_3)
$$

ale można skorzystać z wekotoryzacji i zrobić tak:

$$
\frac{\partial L}{\partial y_{pred_i}} = \nabla_{y_{pred}} L  = \begin{bmatrix} \frac{2}{N}(y_{pred_1} - y_1) \\ \frac{2}{N}(y_{pred_2} - y_2) \\ ... \\ \frac{2}{N}(y_{pred_N} - y_N) \end{bmatrix} = \frac{2}{N}(y_{pred} - y)
$$

Jak również widać ponieżej dla pochodnych nie używam $\nabla$. Jest
to skrót myślowy (i de facto błąd matematyczny). Zakładam, że
wynikiem $\frac{\partial l}{\partial y_{pred}}$ jest wektor, a potem
w backropie macierze. No w teorii to błąd, bo takie coś to gradient,
także powinna być $\nabla$, która to oznacza różniczkowanie po
całym wektorze. Niby błąd, ale stosowany dla uproszczenia
zapisu backropu.

`Pomyśleć czy nie poprawić BŁĘDU`

Oczywiście do wartości funkcji strat dochodzi regularyzacja, ale to nie tutaj.

$L$ nie jest funkcją dwóch zmiennych, gdyż $y_{pred}$ to w sumie funkcja
dowolnej ilości zmienych (zazwyczaj dużej - wagi, biasy).

## MSE

$$
L(y_{pred}, y) = \frac{1}{N} \sum _{i=1}^N (y_{pred_i} - y_i)^2
$$

$$
\frac{\partial L}{\partial y_{pred}} = \frac{2}{N}(y_{pred} - y)
$$

## MAE

$$
L(y_{pred}, y) = \frac{1}{N} \sum_{i=1}^N | y_{pred_i} - y_i |
$$

$$
\frac{\partial L}{\partial y_{pred}} = \frac{1}{N}(sign(y_{pred} - y))
$$

$$
sign() = \text{signum (znak) - taka funkcja}
$$

## HuberLoss

Hybryda MSE i MAE. Mały błąd bezwzględny to MSE, jak duży to MAE. W ten
sposób duże błędy (outliery) nie są podnoszone do kwadratu.

$$
L(y_{pred}, y) =
\begin{cases} 
0.5 (y_{pred} - y)^2 & \text{dla } | y_{pred} - y | \le \delta \\ 
\delta |y _{pred} - y | - 0.5 \delta^2 & \text{dla } | y_{pred} - y | \gt \delta 
\end{cases}
$$

$$
\frac{\partial L}{\partial y_{pred}} = 
\begin{cases} 
y_{pred} - y & \text{dla } | y_{pred} - y | \le \delta \\ 
\delta sign(y_{pred} - y) & \text{dla } | y_{pred} - y | \gt \delta 
\end{cases}
$$

## BinaryCrossEntropy

Szczególna postać cross entropy. Bardzo dobra pochodna, gdy na warstwie
wyjściowej jest sigmoid + 1 neuron. Funkcja ta potężnie każe
za zbyt pewny (i błędny) wybór, gdyż jak widać jeden człon się usunie, np.

- mamy klase 0, a sieć mówi, że 1 (daje np. 0.9999, a threshold to 0.5).

także $y_{pred} = 0.9999$, a $y = 0$:

$$
L = -(0 * \ln(0.9999) + (1 - 0) \ln(1 - 0.9999)) = 9,210
$$

W zależności od klasy 0 czy 1. Jeden z członów się redukuje (Więcej w aktywacje.md -> sigmoid -> Ciekawe)

---

$$
L(y_{pred}, y) = -\frac{1}{N}\sum_{i=1}^N y_i \ln(y_{pred_i}) + (1 - y_i) \ln(1 - y_{pred_i})
$$

$$
\frac{\partial L}{\partial y_{pred}} = -\frac{1}{N}(\frac{y}{y_{pred}} - \frac{1-y_i}{1-y_{pred}}) = \frac{1}{N}(\frac{1-y}{1-y_{pred}} - \frac{y}{y_{pred}}) = \frac{1}{N}\frac{y_{pred}-y y_{pred}-y + yy_{pred}}{(1-y_{pred})y_{pred}} = \frac{1}{N}\frac{y_{pred} - y}{y_{pred}(1-y_{pred})}
$$

## CategoricalCrossEntropy

Dla klasyfikacji wieloklasowej (softmax). Pochodna jest używana (przeze mnie), ale
nie w takiej czystej postaci (więcej -> problemy_softmaxowe.md).
Uogólnienie binary cross entropy, działa tak samo, np.

3 klasy -> Polska, Francja, Niemcy (np. gdzie wykonano zdjęcie?)

takze wektor $y = [0,1,2,1]$ znaczy [Polska, Francja, Niemcy, Francja]

nie można czegos takiego wrzucic, takze trzebe zonehotencodowac

$$
y = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 1 \\ 0 & 1 & 0\end{bmatrix}
$$

no teraz po staremu, dla 1 próbki (1 wiersza).

$$
y = [1, 0, 0 ]
$$

czyli 100% Polska, ale sieć powie tak: $[0.4, 0.5, 0.1]$

$$
L = -(1 * \ln(0.4) + 0 * \ln(0.5) + 0 * \ln(0.1)) = 0.91
$$

---

$$
L(y_{pred}, y) = -\frac{1}{N} \sum_{i=1}^N y_i \ln(y_{pred_i})
$$

$$
\frac{\partial L}{y_{pred}} = -\frac{1}{N} \frac{y}{y_{pred}}
$$