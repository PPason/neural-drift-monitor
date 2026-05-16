# Metryki

## Prędkość

- Główna metryka

$$
v = || W_t - W_{t-1} ||_2
$$

## Przyspieszenie prekości

- przyspieszenie tempa zmian wag

$$
a = v_t - v_{t-1}
$$

## Cosine similarity

- Wartości od -1 do 1

`TO-DO coś z nią zrobić, bo wydaje się być bez sensu, gdyż mierzy podobieństwo
w chwilach t i t-1, powinno raczej być u i t. Żeby nie były to chwile oddalone od siebie
o 1 krok, tylko np. w chwili gdy prędkość jest stabilna i gdy staje się niestabilna.`

$$
similarity(W_t, W_{t-1}) = \frac{\sum (W_t \odot W_{t-1})}{|| W_t ||_2 *|| W_{t-1}||_2}
$$

Powinno być raczej:

$$
similarity(\Delta W_t, \Delta W_{t-1})
$$

gdzie 

$$
\Delta W_t = W_t - W_{t-1} 
$$

$$
\Delta W_{t-1} = W_{t-1} - W_{t-2} 
$$

## EMA prędkość

- Redukuje szum pędkości

$$
\hat{v_t} = \alpha \hat{v}_{t-1} + (1 - \alpha) v_t
$$