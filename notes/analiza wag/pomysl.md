# Przetestować takie coś

Zamiast $W$ używać $\Delta W$.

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
similarity_t = similarity(\Delta W_t - \Delta W_{t-1}) = \frac{\sum (\Delta W_t \odot \Delta W_{t-1})}{|| \Delta W_t ||_2 * || \Delta W_{t-1}||_2}
$$