## Navigation

-> [Main](readme.md)

-> [MLP](docs/MLP_readme.md)

-> [Metrics](docs/Metrics_readme.md)

-> [Monitor](docs/Monitor_readme.md)

## Charts and animations

### Charts

`IMPORTANT:` Use charts and animations with Monitor class!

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
chart = PerNetTrajectoryChart(n_layers=None, cut_first_n_chunks=0, method='pca', save_chart=False, filename="trajectory_per_net.png")
```

##### PerLayerTrajectoryChart

```python
chart = PerLayerTrajectoryChart(n_layers=None, cut_first_n_chunks=0, method='pca', save_chart=False, filename="trajectory_per_layer.png")
```

#### Norms

L2 norms of weights.

##### PerNetNormsChart

```python
chart = PerNetNormsChart(n_layers=None, cut_first_n_chunks=0, save_chart=False, filename="norms_per_net.png")
```

##### PerLayerNormsChart

```python
chart = PerLayerTrajectoryChart(n_layers=None, cut_first_n_chunks=0, save_chart=False, filename="norms_per_layer.png")
```

#### Metrics

##### PerNetMetricsChart

```python
chart = PerNetMetricsChart(n_layers=1, cut_first_n_chunks=0, chart_filter=None, filter_attribute=None, save_chart=False, filename="metrics_per_net.png")
```

##### PerLayerMetricsChart

```python
chart = PerLayerMetricsChart(n_layers=None, cut_first_n_chunks=0, chart_filter=None, filter_attribute=None, save_chart=False, filename="_per_layer.png")
```

#### Heatmaps

Heatmaps uses KDE, bandwith can be adjusted by bandwith parameter.

##### PerNetWeightsHeatMapChart

```python
chart = PerNetWeightsHeatMapChart(n_layers=None, cut_first_n_chunks=0, bandwidth=0.5, save_chart=False, filename="heatmap_per_net.png")
```

##### PerLayerWeightsHeatMapChart

```python
chart = PerLayerWeightsHeatMapChart(n_layers=None, cut_first_n_chunks=0, bandwidth=0.5, save_chart=False, filename="heatmap_per_layer.png")
```

#### Loss

`IMPORTANT`: Don't use this in Monitor.

```python
chart = LossChart(errors, cut_first_n_chunks=0, chart_filter=None, filter_attribute=None, filename="loss.png")
```

### Animations

They can be little laggy, so better save them.

#### Heatmaps

##### PerNetWeightsHeatMapAnimation

```python
animation = PerNetWeightsHeatMapAnimation(n_layers=None, window_size=100, cut_first_n_chunks=0, bandwidth=0.5, save_animation=False, filename="heatmap_animation.gif")
```

##### PerLayerWeightsHeatMapAnimation

```python
animation = PerLayerWeightsHeatMapAnimation(n_layers=None, window_size=100, cut_first_n_chunks=0, bandwidth=0.5, save_animation=False, filename="heatmap_animation.gif")
```