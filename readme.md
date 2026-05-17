# How to use?

## MLP

### Parameters

- n_epochs = amount of iterations (in case of fit()), default = 100
- threshold = decides to which class y is assigned, default = 0.5
- random_state = seed for initializers, default = None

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

### Loss function

```python
loss = BinaryCrossEntropy()
loss = HuberLoss(delta=1)
loss = MAE()
loss = MSE()
loss = SoftmaxCrossEntropy()
loss = SoftmaxMSE() # not available yet
```

### Optimizer

```python
optimizer = Adam(learning_rate=0.001, momentum_coefficient_1=0.9, momentum_coefficient_2=0.999, clip_threshold=1)
optimizer = GradientDescent(learning_rate=0.001, clip_threshold=1)
optimizer = GradientDescentMomentum(learning_rate=0.001, momentum_coefficient=0.9, clip_threshold=1)
optimizer = RMSprop(learning_rate=0.001, gamma=0.9, clip_threshold=1)
optimizer = AdaGrad(learning_rate=0.01, clip_threshold=1)
```

### Regularization

```python
regularization = Ridge(l=0.001)
regularization = Lasso(l=0.001)
```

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

mlp.partial_fit(X_chunk y_chunk)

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

#### Erorrs

To get them use .errors. This will return list of errors of each iteration/batch (depends of fit() or partial_fit())

```pyhton
mlp = MLP()

...

errors = mlp.errors
```

### Crucial!

SoftmaxCrossEntropy() is softmax connected with cross entropy. As 
activation function in last layer use Linear() and set amount of 
neurons to amount of classes.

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

### Monitor