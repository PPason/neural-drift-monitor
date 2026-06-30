# Navigation

-> [Main](../readme.md)

-> [MLP](MLP_readme.md)

-> [Visualizations](Visualizations_readme.md)

-> [Metrics](Metrics_readme.md)

-> [Config](Config_readme.md)

# Monitor

```python
monitor = Monitor(charts, animations, delta_t=1)
```

delta_t parameter tells the difference between time in which
samples are collected and analyzed (metrics are calculated).

charts is a list of Charts, can be chosen from:
- PerNetTrajectoryChart
- PerLayerTrajectoryChart
- PerNetNormsChart
- PerLayerNormsChart
- PerNetMetricsChart
- PerLayerMetricsChart

You can choose all of them or how many you want. Pass them as charts (list) argument
into Monitor.

animations is a list of Animations, can be chosen from:
- PerNetWeightsHeatmapAnimation
- PerLayerWeightsHeatmapAnimation

# Hooks

For any knowledge about metrics below see: [Metrics](docs/Metrics_readme.md)

Monitor class contains list of Analyzers
- at index 0: PerNetAnalyzer
- at index 1: PerLayerAnalyzer

to access it use: 

```python
monitor.analyzers[0].METHOD() # per net analyzer
monitor.analyzers[1].METHOD() # per layer analyzer
```

## get_metrics()

- Per Net

- Per Layer

## get_last_metrics()

You can get chosen last metric, for each layer and whole net. Make sure
that you use correct chart.

Format:

- Per Net

```JSON
{
  "Per Net": {
    "velocity": x,
    "acceleration": y,
    "cosine_similarity": z,
    "ema_velocity": t
  }
}
```

To get last velocity value use:

```python
monitor.get_last_metrics()["Per Net"]["velocity"]
```

- Per Layer

Example for 3 layer MLP.

```JSON
{
  "Per Layer": {
    0: {
      "velocity": x0,
      "acceleration": y0,
      "cosine_similarity": z0,
      "ema_velocity": t0
    },
    1: {
      "velocity": x1,
      "acceleration": y1,
      "cosine_similarity": z1,
      "ema_velocity": t1
    },
    2: {
      "velocity": x2,
      "acceleration": y2,
      "cosine_similarity": z2,
      "ema_velocity": t2
    }
  }
}
```

To get last velocity value of first layer use:

```python
monitor.get_last_metrics()["Per Layer"][0]["velocity"]
```

## get_delta_w_t()

`Important!`: You will get last $\Delta W_t$, not entire history. 
PerNet getter will give you flatten vector of shapes (1xn) where
n is amount of weights in whole net. PerLayer will give you original
vectors (for example, last layer of binary classification) or matrices.

- Per Net

```JSON
{
  "delta_w_t": x
}
```

```python
monitor.analyzers[0]["delta_w_t"]
```

- Per Layer

Example for 3 layer MLP.

```JSON
{
  0: {
    "delta_w_t": x
  },
  1: {
    "delta_w_t": y
  },
  2: {
    "delta_w_t": z
  }
}
```

To get last $\Delta W_t$ from second layer use:

```python
monitor.analyzers[1][1]["delta_w_t"]
```

## get_delta_w_t_minus_1()

`Important!`: You will get last $\Delta W_{t-1}$, not entire history. 
PerNet getter will give you flatten vector of shapes (1xn) where
n is amount of weights in whole net. PerLayer will give you original
vectors (for example, last layer of binary classification) or matrices.

- Per Net

```JSON
{
  "delta_w_t_minus_1": x
}
```

```python
monitor.analyzers[0]["delta_w_t_minus_1"]
```

- Per Layer

Example for 3 layer MLP.

```JSON
{
  0: {
    "delta_w_t_minus_1": x
  },
  1: {
    "delta_w_t_minus_1": y
  },
  2: {
    "delta_w_t_minus_1": z
  }
}
```

To get last $\Delta W_{t-1}$ from second layer use:

```python
monitor.analyzers[1][1]["delta_w_t_minus_1"]
```

## get_weights_history()

- PerNet

```JSON
{
  "weights_history": x
}
```

```python
monitor.analyzers[0]["weights_history"]
```

- PerLayer

```JSON
{
  0: {
   "weights_history": x
  },
  1: {
   "weights_history": y
  },
  2: {
   "weights_history": z
  }
}
```

To get weights history from second layer use:

```python
monitor.analyzers[1][1]["weights_history"]
```