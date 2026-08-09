## Navigation

-> [Main](../readme.md)

-> [Visualizations](Visualizations_readme.md)

-> [Metrics](Metrics_readme.md)

-> [Monitor](Monitor_readme.md)

-> [Config](Config_readme.md)

-> [Detector](Detector_readme.md)

## MLP

### Parameters

- n_epochs = amount of iterations (in case of fit()), default = 100
- threshold = decides to which class $y_{pred}$ is assigned (in case of binary classification), default = 0.5
- random_state = seed for initializers, default = None
- n_classes = use only in data streams and with softmax, amount of classes, default = 2
- batch_size = size of batch (in case of mini-batches), default = 200
in stream should be set as this parameter

### Activation Functions

```python
activation = ReLU()
activation = LeakyReLU(alpha=0.01)
activation = Tanh()
activation = Sigmoid()
activation = Softplus()
activation = Linear()
```

More here: [Activations](MLP/Activations_readme.md)

### Initializers

```python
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
```

### Optimizers

```python
optimizer = Adam(learning_rate=0.001, momentum_coefficient_1=0.9, momentum_coefficient_2=0.999, clip_threshold=1)
optimizer = AdamW(learning_rate=0.001, momentum_coefficient_1=0.9, momentum_coefficient_2=0.999, weight_decay=0.001, clip_threshold=1)
optimizer = GradientDescent(learning_rate=0.001, clip_threshold=1)
optimizer = GradientDescentMomentum(learning_rate=0.001, momentum_coefficient=0.9, clip_threshold=1)
```

More here: [Optimizers](MLP/Optimizers_readme.md)

### Regularizations

```python
regularization = Ridge(l=0.001)
regularization = Lasso(l=0.001)
```

More here: [Regularizations](MLP/Regularization_readme.md)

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

#### Loss

To get them use .losses. This will return list of errors of each iteration/batch (depends of fit() or partial_fit())

```python
mlp = MLP()

...

errors = mlp.errors
```

## Use case

### Binary classification

```python
mlp = MLP()

mlp.add_optimizer(GradientDescentMomentum())
mlp.add_loss_function(BinaryCrossEntropy())

mlp.add_layer(100, ReLu(), He())
mlp.add_layer(100, ReLu(), He())
mlp.add_layer(1, Sigmoid(), Xavier())

# Use 1 neruon when using BinaryCrossEntropy
```

You can also do

```python
mlp = MLP()

mlp.add_optimizer(GradientDescentMomentum())
mlp.add_loss_function(SoftMaxCrossEntropy())

mlp.add_layer(100, ReLu(), He())
mlp.add_layer(100, ReLu(), He())
mlp.add_layer(2, Linear(), Xavier())
```

### Multiclass classification

`IMPORTANT:`
SoftmaxCrossEntropy() is softmax connected with cross entropy. As 
activation function in last layer use Linear() and set amount of 
neurons to amount of classes.

```python
mlp = MLP()

mlp.add_optimizer(GradientDescentMomentum())
mlp.add_loss_function(SoftMaxCrossEntropy())

mlp.add_layer(100, ReLu(), He())
mlp.add_layer(100, ReLu(), He())
mlp.add_layer(10, Linear(), Xavier())

# Use Linear in last layer when using SoftMaxCrossEntropy().
# Amount of neurons in Linear layer = amount of classes.
```