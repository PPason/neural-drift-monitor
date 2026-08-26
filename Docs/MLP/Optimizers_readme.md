# Navigation

-> [MLP](../MLP_readme.md)

# Optimizers

## Gradient Descent

$$
\theta = \theta - \eta \nabla_{\theta} J(\theta)
$$

## Gradient Descent Momentum

$$
v_t = \gamma v_{t-1} + \eta \nabla_{\theta} J(\theta)
$$

$$
\theta = \theta - v_t
$$

## Adam

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_t) g_t
$$

$$
v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2
$$

$$
\hat{m}_t = \frac{m_t}{1-\beta_1^t}
$$

$$
\hat{v}_t = \frac{v_t}{1-\beta_2^t}
$$

$$
\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon}\hat{m}_t
$$