# Funkcje aktywacji

## Wartości

- ReLu $ \in [0, \infty]$
- LeakyRelu $ \in [\text{zalezy}, \infty]$
- Softplus $ \in [0, \infty]$
- Tanh $ \in [-1, 1] $
- (Sigmoid, Softmax) $ \in [0,1]$

## ReLu

Nie jest różniczkowalne. Uśmierca neurony ujemne - 'Dying ReLu' - Może być
to dobre, ale też i złe.

$$
f(x) = \max(0, x) = 
\begin{cases} 
x & \text{dla } x > 0 \\ 
0 & \text{dla } x \le 0 
\end{cases}
$$

albo

$$
f(x) = \frac{x + |x|}{2}
$$

$$
\frac{d f}{d x} = 
\begin{cases} 
1 & \text{dla } x > 0 \\ 
0 & \text{dla } x \le 0 
\end{cases}
$$

Tu jest problem.

$$
\lim_{x->0^-} \frac{d f}{d x} = 0
$$

$$
\lim_{x->0^+} \frac{d f}{d x} = 1
$$

:O

dlatego to poniżej.

$$
\frac{d f(0)}{d x} = 0
$$

## LeakyReLU

Nie uśmierca neuronów ujemnych.
I pomaga z problemem ReLu - 'Gradient Vanishing'.

$\alpha$ to mała liczba, np. 0.001.

$$
f(x) = \max(x \alpha, x) = 
\begin{cases} 
x & \text{dla } x > 0 \\ 
x \alpha & \text{dla } x \le 0 
\end{cases}
$$

$$
\frac{\partial f}{\partial x} = 
\begin{cases} 
1 & \text{dla } x > 0 \\ 
\alpha & \text{dla } x \le 0 
\end{cases}
$$

Ten sam problem co w ReLu.

$$
\frac{d f(0)}{d x} = \alpha
$$

## Softplus

Taka ciekawostka. Podobne do ReLu, ale ciągłe. Nie zabija neuronów ujemnych.

$$
f(x) = \ln (1+e^x)
$$

$$
\frac{d f}{d x} =
\frac{e^{x}}{1+e^{x}} =
\frac{e^x}{e^x(e^{-x}+1)} =
\frac{1}{1 + e^{-x}} = \sigma(x)
$$

Ale zwrot akcji :O

$$
f(x) = \int \sigma(x) dx
$$

## Tanh

Tangens hiperboliczny

$$
f(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}
$$

$$
\frac{dl f}{d x} 
= \frac{(e^x + e^{-x})(e^x + e^{-x}) - (e^x - e^{-x})(e^x - e^{-x})}{(e^x + e^{-x})^2}
= \frac{(e^x + e^{-x})^2 - (e^x - e^{-x})^2}{(e^x + e^{-x})^2} =
$$

$$
= \frac{(e^x + e^{-x})^2}{(e^x + e^{-x})^2} - \frac{(e^x - e^{-x})^2}{(e^x + e^{-x})^2}
= 1 - \tanh^2(x)
$$

## Linear

$$
f(x) = x
$$

$$
\frac{d f}{d x} = 1
$$

## Sigmoid

Do klasyfikacji binarnej.

$$
\sigma (x) = \frac{1}{1 + e^{-x}}
$$

$$
\frac{d \sigma(x)}{dx} = \frac{e^{-x}}{(1+e^{-x})^2} = \frac{e^{-x} + 1 - 1}{(1+e^{-x})^2} = \frac{e^{-x} + 1 }{(1+e^{-x})^2} - \frac{1}{(1+e^{-x})^2} = \sigma(x) - \sigma^2(x)= \sigma(x) * (1 - \sigma(x))
$$

Ciekawe:
Sigmoid używany do klasyfikacji binarnej nie zwaraca np. $[0.1, 0.9]$.
Zamiast tego zwraca pojedynczą liczbe (jest 1 neuron). Czyli czy w teorii
to dopiero threshold określa czy jest to klasa 0 czy 1. Na przykład:

$\sigma(z) = 0.9$ i threshold = 0.5, czyli klasa 1 jest definiowana jako
prawdopodbienstwo większa niz 0.5, a klasa 0 jako prawodobieństwo niższe niż
0.5. W tym przypadku klasa 1.

Czyli tak naprawdę threshold odpowiada na pytanie: "Czy klasa 1?" -
- jezeli $sigma(z) > threshold$ to tak
- jezelie nie to nie

## Softmax

K = ilość klas

Przyjmuje logity (liczby), zwraca prawdopodobieństwo.

$$
S_i = \frac{e^{z_i}}{\sum_{j=1}^K e^{j_i}}
$$

$$
i = j
$$

$$
\frac{\partial S_i}{\partial z} =
\frac{e^{z_i^2} \sum_{j=1}^K e^{j_i} - e^{z_i^2}}{(\sum_{j=1}^K e^{j_i})^2} =
\frac{e^{z_i^2 \sum_{j=1}^K e^{j_i}}}{(\sum_{j=1}^K e^{j_i})^2} - \frac{(e^{z_i})^2}{(\sum_{j=1}^K e^{j_i})^2} =
S_i - S_i^2 = S_i (1 - S_i)
$$

$$
i \neq j
$$

$$
\frac{\partial S_i}{\partial z} = 
\frac{-e^{z_i} e^{z_j}}{(\sum_{j=1}^K e^{j_i})^2} =
-S_i S_j
$$

### Przykład

Są 3 klasy - kot, pies, ptak. Te nazwy to zmienne, ich pochodna to 1.

$$
S_{kot} = \frac{e^{kot}}{e^{kot} + e^{pies} + e^{ptak}}
$$

Pochodne

$$
\frac{\partial S_{kot}}{\partial kot} = \frac{e^{kot} (e^{kot} + e^{pies} + e^{ptak}) - e^{kot^2}}{(e^{kot} + e^{pies} + e^{ptak})^2}
= \frac{e^{kot}}{e^{kot} + e^{pies} + e^{ptak}} -
(\frac{e^{kot}}{e^{kot} + e^{pies} + e^{ptak}})^2
$$

$$
\frac{\partial S_{kot}}{\partial kot} = S_{kot} - S^2_{kot} = S_{kot} (1 - S_{kot})
$$

ale mamy jeszcze psa i ptaka

$$
\frac{\partial S_{kot}}{\partial pies} = 
\frac{0 - e^{kot} e^{pies}}{(e^{kot} + e^{pies} + e^{ptak})^2} = 
 -S_{kot} S_{pies}
$$

$$
\frac{\partial S_{kot}}{\partial ptak} = 
\frac{0 - e^{kot} e^{ptak}}{(e^{kot} + e^{pies} + e^{ptak})^2} = 
 -S_{kot} S_{ptak}
$$

To samo trzeba zrobic dla $S_{pies}$ i $S_{ptak}$.
W sumie będzie 9 pochodnych, czyli wynikiem będzie macierz (jakobian) o
rozmiarach ilosc klas x ilosc klas.

Patrząc na powyższe można wyróżnić 2 przypadki:
- $\frac{\partial S_{kot}}{\partial kot}$
- $\frac{\partial S_{kot}}{\partial pies}$ lub $\frac{\partial S_{kot}}{\partial ptak}$ 

tzn. $i = j$ lub $i \neq j$.

To samo dotyczy psa i ptaka.

$$
\begin{equation}
\frac{\partial S_i}{\partial z} =
\begin{pmatrix}
  S_{kot}(1 - S_{kot}) & -S_{pies} S_{kot} & -S_{ptak} S_{kot} \\
  -S_{kot} S_{pies} & S_{pies}(1 - S_{pies}) & -S_{ptak} S_{pies} \\
  -S_{kot} S_{ptak} & -S_{pies} S_{ptak} & S_{ptak}(1 - S_{ptak}) \\
\end{pmatrix}
\end{equation}
$$

$i = j$ to przekatna.

------

Pochodną softmaxa mozna tez zapisać tak:

$$
\frac{\partial S_i}{\partial z} = S_i(\delta - S_j)
$$

$\delta$ to delta Kroneckera, czyli

$$
\delta =
\begin{cases} 
1 & \text{dla } i = j \\ 
0 & \text{dla } i \neq j \ 
\end{cases}
$$ 

## Obrazki

![ReLu](img/ReLu.png)
![Sigmoid](img/sigmoid.png)
![LeakyReLu](img/LeakyRelu.png)
![Tanh](img/Tanh.png)
![Softplus](img/Softplus.png)
![Comparison](img/comparison.png)