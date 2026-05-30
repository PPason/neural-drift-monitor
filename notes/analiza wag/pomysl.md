# Przetestować takie coś

Zamiast $W$ używać $\Delta W$.

# 1

$$
\Delta t = 1
$$

$$
\Delta W_t = W_t - W_{t-1}
$$

$$
\Delta W_{t-1} = W_{t-1} - W_{t-2}
$$

$$
v_t = || \Delta W_t ||_2
$$

$$
a_t = || \Delta W_t - \Delta W_{t-1} ||_2
$$

$$
similarity(\Delta W_t, \Delta W_{t-1}) = \frac{\sum (\Delta W_t \odot \Delta W_{t-1})}{|| \Delta W_t ||_2 * || \Delta W_{t-1}||_2} = \frac{\sum ((W_{t} - W_{t-1}) \odot (W_{t-1} - W_{t-2})}{|| W_{t} - W_{t-1} ||_2 * || W_{t-1} - W_{t-2} ||_2}
$$

# 2

$$
\Delta W_{t} = W_{t} - W_{t - \Delta t}
$$

$$
\Delta W_{t - 1} = W_{t - 1} - W_{t - \Delta t - 1}
$$

$$
v_{t} = || \Delta W_{t} ||_2 = || W_{t} - W_{t - \Delta t} ||_2
$$

$$
a_{t} = || \Delta W_{t} - \Delta W_{t - 1} ||_2 = || W_{t} - W_{t - \Delta t} -  W_{\Delta t - 1} + W_{t - \Delta t - 1} ||_2
$$

$$
similarity(\Delta W_t, \Delta W_{t - 1}) = \frac{\sum (\Delta W_t \odot \Delta W_{t-1})}{|| \Delta W_t ||_2 * || \Delta W_{t-1}||_2} = \frac{\sum ((W_{t} - W_{t - \Delta t}) \cdot (W_{t - 1} - W_{t - \Delta t - 1}))}{|| W_{t} - W_{t - \Delta t} ||_2 * || W_{t - 1} - W_{t - \Delta t - 1} ||_2}
$$

## 3

Spróbować:

$$
a_t = \frac{|| \Delta W_t - \Delta W_{t-1} ||_2}{|| \Delta W_t ||_2}
$$