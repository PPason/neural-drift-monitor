# How to use?

-> [MLP](Docs/MLP_readme.md)

-> [Visualizations](Docs/Visualizations_readme.md)

-> [Metrics](Docs/Metrics_readme.md)

-> [Monitor](Docs/Monitor_readme.md)

-> [Config](Docs/Config_readme.md)

-> [Detector](Docs/Detector_readme.md)

# Packages

```
pip install -r requirements.txt
```

# Use case

- See config.json
- Read [Config](Docs/Config_readme.md)
- Run app.py

# Use case (in code)

```python
# imports

n_chunks = 500

stream = StreamGenerator(n_chunks=n_chunks, chunk_size=200, n_drifts=1)

mlp = MLP(batch_size=200)

mlp.add_optimizer(Adam())
mlp.add_loss_function(SoftmaxCrossEntropy())
# mlp.add_regularization(Ridge(0.001))

mlp.add_layer(100, ReLU(), He())
mlp.add_layer(2, Linear(), Xavier())

delta_t = 1

charts = [PerNetMetricsChart(),
          PerLayerMetricsChart(),
          PerNetTrajectoryChart(),
          PerLayerTrajectoryChart(),
          PerNetDirectionTrajectoryChart(),
          PerLayerDirectionTrajectoryChart(),
          PerNetWeightsHeatMapChart(kernel_bandwidth="silverman"), # you can also use float number or 'scott'
          PerLayerWeightsHeatMapChart(kernel_bandwidth=["silverman", "silverman"])]

animations = [PerLayerWeightsHeatMapAnimation(kernel_bandwidth=["silverman", "silverman"]), PerNetWeightsHeatMapAnimation(kernel_bandwidth="silverman")]

monitor = Monitor(charts, animations, delta_t=delta_t)

for n_chunk in range(n_chunks):
    X_chunk, y_chunk = stream.get_chunk()

    predictions = mlp.predict(X_chunk) # first time = None

    mlp.partial_fit(X_chunk, y_chunk, classes=[0,1])
    monitor.add_weights(copy.deepcopy(mlp.weights))

monitor.mlp_losses = mlp.losses
monitor.plot()

detector = EMADetector(threshold=0.0, min_length=17)
detected_regions = detector.detect(monitor.per_net_analyzer.get_metrics()["velocity"], monitor.per_net_analyzer.get_metrics()["ema_velocity"])

signal = np.array(monitor.per_net_analyzer.get_metrics()["velocity"]) - np.array(monitor.per_net_analyzer.get_metrics()["ema_velocity"])

detection_chart = DetectionChart(signal=signal, threshold=0.0, detector="ema", detections=detected_regions)
detection_chart.plot()

loss_chart = LossChart(mlp.losses)
loss_chart.plot()

plt.show()
```