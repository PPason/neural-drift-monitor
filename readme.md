# How to use?

-> [MLP](docs/MLP_readme.md)

-> [Visualizations](docs/Visualizations_readme.md)

-> [Metrics](docs/Metrics_readme.md)

-> [Monitor](docs/Monitor_readme.md)

-> [Config](docs/Config_readme.md)

-> [Detector](docs/Detector_readme.md)

# Packages

```
pip install -r requirements.txt
```

# Use case

- See config.json
- Read [Config](docs/Config_readme.md)
- Run app.py

# Use case (in code)

```pyhton
# imports

n_chunks = 500

stream = StreamGenerator(n_chunks=n_chunks, chunk_size=200, n_drifts=1)

mlp = MLP(batch_size=200)

mlp.add_optimizer(AdamW())
mlp.add_loss_function(BinaryCrossEntropy())
#mlp.add_regularization(Ridge(0.001))

mlp.add_layer(100, ReLU(), He())
mlp.add_layer(1, Sigmoid(), Xavier())

delta_t = 1

charts = [PerNetMetricsChart(), PerLayerMetricsChart()]

animations = [PerLayerWeightsHeatMapAnimation(), PerNetWeightsHeatMapAnimation()]

monitor = Monitor(charts, animations, delta_t=delta_t)

for n_chunk in range(n_chunks):
    X_chunk, y_chunk = stream.get_chunk()

    predictions = mlp.predict(X_chunk) # first time = None

    mlp.partial_fit(X_chunk, y_chunk, classes=[0,1])
    monitor.add_weights(copy.deepcopy(mlp.weights))

monitor.plot()

loss_chart = LossChart(mlp.errors)
loss_chart.plot()

plt.show()
```