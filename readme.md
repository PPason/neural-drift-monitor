# How to use?

-> [MLP](docs/MLP_readme.md)

## Monitor and Charts

### Charts

`IMPORTANT:` Use charts with Monitor class!

`IMPORTANT: `You don't have to set n_layers attribute, it will be automatically set
(based on weights list).

PerNet means that net is treated as a whole. And PerLayer means that each
layer is treated individually. In per net scenario all weights matrices
are flattened into 1 vector.

#### Filters

You can set it in Metrics and Loss charts. You have to set chart_filter
parameter to:
- "gaussian"
- "median"

You can also set filter_attribute parameter. For gaussian filter it is
sigma (default = 1) and for median parameter it is size (default = 3).

#### Trajectory

Trajectory of weights is 2D chart where axes are chosen weights. They are
chosen by dimensionality reduction method (where n_components=2), you can choose:
- PCA (method="pca")
- tSNE (method="tsne")
- UMAP (method="umap")

##### PerNetTrajectoryChart

```python
chart = PerNetTrajectoryChart(n_layers=None, cut_first_n_chunks=0, method="pca")
```

##### PerLayerTrajectoryChart

```python
chart = PerLayerTrajectoryChart(n_layers=None, cut_first_n_chunks=0, method="pca")
```

#### Norms

L2 norms of weights.

##### PerNetNormsChart

```python
chart = PerNetNormsChart(n_layers=None, cut_first_n_chunks=0)
```

##### PerLayerNormsChart

```python
chart = PerLayerTrajectoryChart(n_layers=None, cut_first_n_chunks=0)
```

#### Metrics

##### PerNetMetricsChart

```python
chart = PerNetMetricsChart(n_layers=None, cut_first_n_chunks=0, chart_filter=None, filter_attribute=None)
```

##### PerLayerMetricsChart

```python
chart = PerLayerMetricsChart(n_layers=None, cut_first_n_chunks=0, chart_filter=None, filter_attribute=None)
```

#### Loss

`IMPORTANT`: Don't use this in Monitor.

```python
chart = LossChart(errors, cut_first_n_chunks=0, chart_filter=None, filter_attribute=None)
```

### Monitor

```python
monitor = Monitor(charts, delta_t=1)
```

delta_t parameter tells the difference between time in which
samples are collected and analyzed (metrics are calculated).

charts is list of Charts, can be chosen from:
- PerNetTrajectoryChart
- PerLayerTrajectoryChart
- PerNetNormsChart
- PerLayerNormsChart
- PerNetMetricsChart
- PerLayerMetricsChart

You can choose all of them or how many you want. Pass them as charts (list) argument
into Monitor.

#### get_last_metrics()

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

To get last velocity value use monitor.get_last_metrics["Per Net"]["velocity"]

- Per Layer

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

To get last velocity value of first layer use monitor.get_last_metrics["Per Layer"][0]["velocity"]

# Use case

```pyhton
# imports

n_chunks = 1000

stream = StreamGenerator(n_chunks=n_chunks, chunk_size=500, n_drifts=3, concept_sigmoid_spacing=5, random_state=1231)

mlp = MLP(random_state=1231)

mlp.add_optimizer(GradientDescentMomentum())
mlp.add_loss_function(BinaryCrossEntropy())
#mlp.add_regularization(Lasso(l=0.001))

mlp.add_layer(32, LeakyReLu(), He())
mlp.add_layer(32, LeakyReLu(), He())
#mmlp.add_layer(8, ReLu(), He())
mlp.add_layer(1, Sigmoid(), Xavier())

first = True

charts = [PerNetMetricsChart(cut_first_n_chunks=50)]

monitor = Monitor(charts, delta_t=5)

for n_chunk in range(n_chunks):
    X_chunk, y_chunk = stream.get_chunk()

    if first:
        mlp.partial_fit(X_chunk, y_chunk)
        first = False
        monitor.add_weights(mlp.weights.copy())
        continue

    predictions = mlp.predict(X_chunk)

    mlp.partial_fit(X_chunk, y_chunk)
    monitor.add_weights(mlp.weights.copy())

monitor.plot()

loss_chart = LossChart(mlp.errors)
loss_chart.plot()

plt.show()
```