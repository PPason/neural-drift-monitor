# Navigation

-> [Main](../readme.md)

-> [MLP](MLP_readme.md)

-> [Visualizations](Visualizations_readme.md)

-> [Metrics](Metrics_readme.md)

-> [Config](Config_readme.md)

-> [Detector](Detector_readme.md)

# Monitor

Monitor is a main component which purpose is to collect, save and manage 
weights.

It stores:
- Quantifier
- Analyzers
- WeightsHistory

To use Monitor:

```python
monitor = Monitor(charts, animations, delta_t=1)
```

delta_t parameter tells the difference between time in which
samples are collected and analyzed (metrics are calculated).

To collect weights use:

```python
monitor.add_weights(mlp.weights.copy())
```

add_weights method passes weights to proper analyzers (per net or per layer), but
before it's role is to transform matrices into 1 vector and then pass it
to per net analyzer. Before it is done - it saves weights in WeightsHistory class. It is
worth noting that flattened weights are normalized before:

$$
W_i = \frac{W_i}{||W_{i} ||}
$$

where $i$ is number of layer.

It was done in order to make smaller layers appear better and make
more chances in PCA. It is also worth telling that [Metrics](Metrics_readme.md)
per net are not normalized.

```puthon
 def add_weights(self, weights):
        if not self._inited:
            self._init()

        flattened_weights = self._flatten(weights)
        normalized_weights = self.layer_normalization.normalize(weights)
        normalized_flattened_weights = self._flatten(normalized_weights)

        self.weights_history.put_flattened_layer(weights)
        self.weights_history.put_flattened_net_normalized(normalized_flattened_weights)

        for chart in self.charts:
            if isinstance(chart, WeightsHistoryDemanding):
                continue

            if isinstance(chart, PerLayer):
                chart.add_weights(weights)
            if isinstance(chart, PerNet):
                chart.add_weights(flattened_weights)

        self.analyzers[1].analyze(weights)
        self.analyzers[0].analyze(flattened_weights)
```

Another important method is plot. It is essential to visualizations and
quantifier. Firstly, this method uses quantifier to perform pca and saves
it in QuantifierHistory class which is attribute of Quantifier. Then 
passes needed data to chosen (by user) charts and animations.

charts is a list of Charts, can be chosen from:
- PerNetTrajectoryChart
- PerLayerTrajectoryChart
- PerNetDirectionTrajectoryChart
- PerLayerDirectionTrajectoryChart
- PerNetMetricsChart
- PerLayerMetricsChart
- PerNetWeightsHeatmapChart
- PerLayerWeightsHeatmapChart

You can choose all of them or how many you want. Pass them as charts (list) argument
into Monitor.

animations is a list of Animations, can be chosen from:
- PerNetWeightsHeatmapAnimation
- PerLayerWeightsHeatmapAnimation

You cannot use LossChart and DetectionsChart in Monitor.

In order to use 3d trajectories charts you have to pass loss to Monitor.
Do it after stream processing is finished.

```
monitor.mlp_losses = mlp.losses
```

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

## get_last_metrics()

You can get chosen last metric, for each layer and whole net. Make sure
that you use correct chart.

- Per Net

```JSON
{
  "Per Net": {
    "velocity": x,
    "acceleration": y,
    "ema_acceleration": z,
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
      "ema_acceleration": z0,
      "ema_velocity": t0
    },
    1: {
      "velocity": x1,
      "acceleration": y1,
      "ema_acceleration": z1,
      "ema_velocity": t1
    },
    2: {
      "velocity": x2,
      "acceleration": y2,
      "ema_acceleration": z2,
      "ema_velocity": t2
    }
  }
}
```

To get last velocity value of first layer use:

```python
monitor.get_last_metrics()["Per Layer"][0]["velocity"]
```

## get_metrics()

You can obtain list of chosen metric. Works the same as get_last_metrics()
but it returns whole list, not only last element.