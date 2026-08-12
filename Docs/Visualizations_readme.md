## Navigation

-> [Main](../readme.md)

-> [MLP](MLP_readme.md)

-> [Metrics](Metrics_readme.md)

-> [Monitor](Monitor_readme.md)

-> [Config](Config_readme.md)

-> [Detector](Detector_readme.md)

## Charts and animations

### Charts

`IMPORTANT:` Use charts and animations with Monitor class! (it doesn't apply to Loss and detection charts)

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
chosen by PCA (where n_components=2).

$$
W_{PCA} = PCA(W_1, W_2, W_3, .., W_n)
$$

where $W_t$ is vector of weights from t chunk, n is amount of chunks. Those 
vectors have to been merged into matrix with shape $n \times k$ where $n$ is
amount of chunks and $k$ is amount of weights. Therefore $W_{PCA}$ is 
matrix with shape $n \times 2$.

##### PerNetTrajectoryChart

```python
chart = PerNetTrajectoryChart(n_layers=None, cut_first_n_chunks=0, every_nth=1, type='2d', save_chart=False, filename="trajectory_per_net")
```

##### PerLayerTrajectoryChart

```python
chart = PerLayerTrajectoryChart(n_layers=None, cut_first_n_chunks=0, every_nth=1, type='2d', save_chart=False, filename="trajectory_per_layer")
```

##### Attributes

- n_layers - Ignore it. It will be set automatically.
- cut_first_n_chunks - how many chunks chunks should be erased. Note that
it is deletion from chart, not from PCA.
- every_nth - if set to 0 every data point will be displayed. If set
to 2 every second data point will be displayed. If set to n every nth data point
will be displayed.
- type - "2d" or "3d". If "3d" make sure to pass mlp.losses to monitor after
stream processing is done.
- save_chart - tells if chart will be saved. Directory of saved things can
be changed in save_config.py, by default it is /saved directory.
- filename - filename.

If you want to have trajectory in color based on loss - pass the losses value
to monitor or directly to this chart (loss attribute).

#### DirectionTrajectory

Same as trajectory chart but:

$$
W_{PCA} = PCA(W_2 - W_1, W_3 - W_2, ..,, W_n - W_{n-1})
$$

Color indicates time, the darker - the earlier in time.

##### PerNetDirectionTrajectoryChart

```python
chart = PerNetDirectionTrajectoryChart(n_layers=None, cut_first_n_chunks=0, every_nth=1, save_chart=False, filename="direction_trajectory_per_net")
```

##### PerLayerDirectionTrajectoryChart

```python
chart = PerLayerDirectionTrajectoryChart(self, n_layers=None, cut_first_n_chunks=0, every_nth=1, save_chart=False, filename="direction_trajectory_per_layer")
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

Heatmaps uses KDE, kernel_bandwidth can be adjusted by bandwith parameter. If kernel_bandwidth is set to 'auto' then Scott bandwidth will be used.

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

#### Detection

`IMPORTANT`: Don't use this in Monitor.

```python
chart = DetectionChart(signal, detections, threshold=None, cut_first_n_chunks=0, save_chart=False, filename="detections")
```

if threshold is None threshold line won't be shown. Detections (detections) can be obtained from Detecto class.
Signal has to be calculated manually (see ...)

### Animations

They can be little laggy, so better save them.

#### Heatmaps

##### PerNetWeightsHeatMapAnimation

```python
animation = PerNetWeightsHeatMapAnimation(n_layers=None, window_size=100, cut_first_n_chunks=0, bandwidth='auto', save_animation=False, filename="heatmap_animation")
```

##### PerLayerWeightsHeatMapAnimation

```python
animation = PerLayerWeightsHeatMapAnimation(n_layers=None, window_size=100, cut_first_n_chunks=0, bandwidth='auto', save_animation=False, filename="heatmap_animation")
```