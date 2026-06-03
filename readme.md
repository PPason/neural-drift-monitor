# How to use?

## MLP

### Parameters

- n_epochs = amount of iterations (in case of fit()), default = 100
- threshold = decides to which class $y_{pred}$ is assigned, default = 0.5
- random_state = seed for initializers, default = None
- n_classes = use only in data streams and with softmax, amount of classes
- batch_size = size of batch (in case of mini-batches), default = 64
in stream should be set as this parameter, default = 2

### Activation Functions

```pyhton
activation = ReLu()
activation = LeakyReLu(alpha=0.01)
activation = Tanh()
activation = Sigmoid()
activation = Softplus()
activation = Linear()
```
### Initializers

```pyhton
initializer = He()
initializer = Xavier()
```

### Loss functions

```python
loss = BinaryCrossEntropy()
loss = HuberLoss(delta=1)
loss = MAE()
loss = MSE()
loss = SoftmaxCrossEntropy()
loss = SoftmaxMSE()
```

### Optimizers

```python
optimizer = Adam(learning_rate=0.001, momentum_coefficient_1=0.9, momentum_coefficient_2=0.999, clip_threshold=1)
optimizer = AdamW(learning_rate=0.001, momentum_coefficient_1=0.9, momentum_coefficient_2=0.999, weight_decay=0.001, clip_threshold=1)
optimizer = GradientDescent(learning_rate=0.001, clip_threshold=1)
optimizer = GradientDescentMomentum(learning_rate=0.001, momentum_coefficient=0.9, clip_threshold=1)
optimizer = RMSprop(learning_rate=0.001, gamma=0.9, clip_threshold=1)
optimizer = AdaGrad(learning_rate=0.01, clip_threshold=1)
```

### Regularizations

```python
regularization = Ridge(l=0.001)
regularization = Lasso(l=0.001)
```

`IMPORTANT:` In case of AdamW use weight_decay parameter. You can still set Lasso or Ridge but it would
do exactly nothing.

### Getters

#### Weights

In order to get weights of every layer use .weights

```python
mlp = MLP()

...

weights = mlp.weights
```

In case of partial_fit() weights are saved in .weights variable and everytime 
partial_fit() is called this variable is changed to new weights.
In case of fit() you unfortunately cannot get weights (this will change).

```python
mlp = MLP()

...

weights = mlp.weights

mlp.partial_fit(X_chunk, y_chunk)

weights = mlp.weights # weights after partial_fit()

...
```

.weights is list of np.array(). Each i index represents weights of i layer.
np.arrays are in their normal shapes (they are not flattened).

```python
weights[0] = weights of first layer 
weights[1] = weights of second layer
...
```

#### Errors

To get them use .errors. This will return list of errors of each iteration/batch (depends of fit() or partial_fit())

```pyhton
mlp = MLP()

...

errors = mlp.errors
```

## Use case

### Binary classification

```pyhton
mlp = MLP()

mlp.add_optimizer(GradientDescentMomentum())
mlp.add_loss_function(BinaryCrossEntropy())

mlp.add_layer(100, ReLu(), He())
mlp.add_layer(100, ReLu(), He())
mlp.add_layer(1, Sigmoid(), Xavier())

# Use 1 neruon when using BinaryCrossEntropy
```

### Multiclass classification

`IMPORTANT:`
SoftmaxCrossEntropy() is softmax connected with cross entropy. As 
activation function in last layer use Linear() and set amount of 
neurons to amount of classes.

```pyhton
mlp = MLP()

mlp.add_optimizer(GradientDescentMomentum())
mlp.add_loss_function(SoftMaxCrossEntropy())

mlp.add_layer(100, ReLu(), He())
mlp.add_layer(100, ReLu(), He())
mlp.add_layer(10, Linear(), Xavier())

# Use Linear in last layer when using SoftMaxCrossEntropy().
# Amount of neurons in Linear layer = amount of classes.
```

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