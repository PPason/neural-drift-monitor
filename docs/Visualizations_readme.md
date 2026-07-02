## Navigation

-> [Main](../readme.md)

-> [MLP](MLP_readme.md)

-> [Metrics](Metrics_readme.md)

-> [Monitor](Monitor_readme.md)

-> [Config](Config_readme.md)

## Charts and animations

### Charts

`IMPORTANT:` Use charts and animations with Monitor class!

`IMPORTANT: `You don't have to set n_layers attribute, it will be automatically set
(based on weights list).

`IMPORTANT: `Default format for charts is .png and for animations .gif.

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
chosen by dimensionality reduction method (where n_components=2).

##### PerNetTrajectoryChart

```python
chart = PerNetTrajectoryChart(n_layers=None, cut_first_n_chunks=0, save_chart=False, filename="trajectory_per_net")
```

##### PerLayerTrajectoryChart

```python
chart = PerLayerTrajectoryChart(n_layers=None, cut_first_n_chunks=0, save_chart=False, filename="trajectory_per_layer")
```

#### Norms

L2 norms of weights.

##### PerNetNormsChart

```python
chart = PerNetNormsChart(n_layers=None, cut_first_n_chunks=0, save_chart=False, filename="norms_per_net")
```

##### PerLayerNormsChart

```python
chart = PerLayerTrajectoryChart(n_layers=None, cut_first_n_chunks=0, save_chart=False, filename="norms_per_layer")
```

#### Metrics

##### PerNetMetricsChart

```python
chart = PerNetMetricsChart(n_layers=1, cut_first_n_chunks=0, chart_filter=None, filter_attribute=None, save_chart=False, filename="metrics_per_net")
```

##### PerLayerMetricsChart

```python
chart = PerLayerMetricsChart(n_layers=None, cut_first_n_chunks=0, chart_filter=None, filter_attribute=None, save_chart=False, filename="_per_layer")
```

#### Heatmaps

Heatmaps uses KDE, kernel_bandwidth can be adjusted by bandwith parameter. If kernel_bandwidth is set to 'auto' then GridSearchCV will be performed.

##### PerNetWeightsHeatMapChart

```python
chart = PerNetWeightsHeatMapChart(n_layers=None, cut_first_n_chunks=0, bandwidth="auto", save_chart=False, filename="heatmap_per_net")
```

##### PerLayerWeightsHeatMapChart

```python
chart = PerLayerWeightsHeatMapChart(n_layers=None, cut_first_n_chunks=0, bandwidth= "auto", save_chart=False, filename="heatmap_per_layer")
```

#### Loss

`IMPORTANT`: Don't use this in Monitor.

```python
chart = LossChart(errors, cut_first_n_chunks=0, chart_filter=None, filter_attribute=None, filename="loss")
```

### Animations

They can be little laggy, so better save them.

#### Heatmaps

##### PerNetWeightsHeatMapAnimation

```python
animation = PerNetWeightsHeatMapAnimation(n_layers=None, window_size=100, cut_first_n_chunks=0, bandwidth=0.5, save_animation=False, filename="heatmap_animation")
```

##### PerLayerWeightsHeatMapAnimation

```python
animation = PerLayerWeightsHeatMapAnimation(n_layers=None, window_size=100, cut_first_n_chunks=0, bandwidth=0.5, save_animation=False, filename="heatmap_animation")
```