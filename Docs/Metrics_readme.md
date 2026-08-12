# Navigation

-> [Main](../readme.md)

-> [Visualizations](Visualizations_readme.md)

-> [MLP](MLP_readme.md)

-> [Monitor](Monitor_readme.md)

-> [Config](Config_readme.md)

-> [Detector](Detector_readme.md)

# Metrics

These metrics are used and displayed in 
- PerNetMetricsChart
- PerLayerMetricsChart

and calculated in Analyzers:
- PerNetAnalyzer
- PerLayerAnalyzer

$$
\Delta W_{t} = W_{t} - W_{t - \Delta t}
$$

$$
\Delta W_{t - 1} = W_{t - 1} - W_{t - \Delta t - 1}
$$

## Velocity

$$
v_{t} = || \Delta W_{t} ||_2 = || W_{t} - W_{t - \Delta t} ||_2
$$

## Acceleration

$$
a_{t} = || \Delta W_{t} - \Delta W_{t - 1} ||_2 = || W_{t} - W_{t - \Delta t} -  W_{t - 1} + W_{t - \Delta t - 1} ||_2
$$

## EMA velocity

$$
\hat{v}_{t+1} = \alpha v_t + (1 - \alpha) \hat{v}_{t}
$$

$$
\alpha = 0.05
$$

## EMA acceleration

$$
\hat{a}_{t+1} = \alpha a_t + (1 - \alpha) \hat{a}_{t}
$$

$$
\alpha = 0.05
$$

Default $\Delta_t$ is 1, so:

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
v_t = || \Delta W_t ||_2 = || W_t - W_{t-1}||_2
$$

$$
a_t = || \Delta W_t - \Delta W_{t-1} ||_2 = || W_t - W_{t-1} - W_{t-1} + W_{t-2}||_2
$$