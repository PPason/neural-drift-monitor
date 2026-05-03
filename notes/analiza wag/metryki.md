# Metryki

## Prędkość

- Główna metryka

$$
v = || W_t - W_{t-1} ||_2
$$

## Przyspieszenie

- zmiana prędkości 

$$
a = v_t - v_{t-1}
$$

## Cosine similarity

- Wartości od -1 do 1

$$
similarity(W_t, W_{t-1}) = \frac{\sum (W_t \odot W_{t-1})}{|| W_t ||_2 *|| W_{t-1}||_2}
$$

## EMA prędkość

- Redukuje szum pędkości

$$
v_t = \alpha v_{t-1} + (1 - \alpha) v_t
$$