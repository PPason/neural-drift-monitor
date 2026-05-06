[## Niszczyciel

Jednym prostym trikiem zniszczył modularność, zobacz jak!

## Jak on to zrobił?

Pochodna softmaxa jest jakobianem (macierzą). Jest to funkcja zależna nie
tylko od jednej wartości, tylko wielu, suma musi być równa 1. Problem
zaczyna się przy pochodnej. Normalnie (ReLu, Sigmoid, Tanh itp.) patrzą
lokalnie na neuron, natomiast softmax (z racji tej sumy) musi spoglądać,
także na inne neurony, by upewnić się, że suma = 1.

### Gdzie problem?

Pochodna batcha dla np. ReLu to macierz, natomiast dla softmaxa będzie to TENSOR,
o wymiarach

- (wielkosc batcha, n, m)

gdyż każda próbka w batchu wytworzu macierz, co sprawi, że np. dla batcha
o wielkości 300 powstanie tensor (300, n, m).

Tak to wygląda w klasie DenseLayer.

```python 
    def backward(self, previous_grad):
        grad = previous_grad * self.activation_function.backward(self.z)
        grad_out = grad @ self.weights.T

        self.weights_grad = (self.previous_a.T @ grad) + self.regularization.backward(self.weights)
        self.biases_grad = np.sum(grad, axis=0, keepdims=True)

        return grad_out
```

Problematyczna linijka

```python 
 grad = previous_grad * self.activation_function.backward(self.z)
```

Czemu?

Znak * to iloczyn Hadamarda, a iloczyn Hadamarda z macierzy (n, m) i tensora (t, n, m) może być problematyczny.

## Sposoby rozwiązania

### Najgorsze

Zrobienie pętli w pętli. Dzięki temu genialnemu rozwiązania uczenie będzie
trwało rozmiar batcha razy dłuzej. Brzmi git.

### Dziwne

Zignorowanie softmaxa. (insekty tego nie polubią).

### Zastosowane - niszczyciel 

Modularność zniszczona. Rozwiązanie polega na połączeniu funkcji aktywacji
(softmaxa) i funkcji straty (categorical cross entropy) w 1 klase.
Pochodna jest liczona lokalnie i wynosi:

$$
\frac{\partial L}{\partial y_{pred}} = \frac{1}{N}(y_{pred} - y)
$$

#### Inne skutki

- Klasy dziedziczące po Loss przyjmują $y$ i $y_{pred}$ jako argumenty. Niestety
w takim rozwiązaniu $y_{pred}$ nie jest predykcją, tylko logitami, które dopiero
na predykcje zostaną zamienione.
- Jeżeli ktoś chce użyć softmaxa (czyli wykonać klasyfikacja wieloklasową) to MUSI
ustawić Linear jako funkcje aktywacji ostatniej warstwy i SoftmaxCrossEntropy jako loss function.

```python 
mlp = MLP()

mlp.add_optimizer(Adam())
mlp.add_loss_function(SoftmaxCrossEntropy())

mlp.add_layer(8, ReLu(), He())
mlp.add_layer(3, Linear(), Xavier())
```

Linear nie zmieni niczego (w przód i wstecz), pełnie role pośrednika między siecią a softmaxem.]()