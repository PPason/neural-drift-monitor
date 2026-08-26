# Navigation

-> [MLP](../MLP_readme.md)

# Regularization

Generally regularization is a penalty added to loss function - $\Omega$ element.
Only weights are regularized (biases aren't).

$$
J(\theta; X; y) = J(\theta; X; y) + \lambda \Omega(\theta)
$$

Definition of the norm is:

$$
|| \mathbf{x} ||_p = (\sum_i | x_i |^p )^\frac{1}{p}
$$

Therefore second norm is:

$$
|| \mathbf{x} ||_2 =
(\sum_i | x_i |^2 )^\frac{1}{2} =
\sqrt{\sum_i x_i^2}
$$

and first norm:

$$
|| \mathbf{x} ||_1 = \sum_i | x_i |
$$

## Lasso

Also known as L1. It is a sum of absolute values of weights.

$$
\Omega(\theta) = || \mathbf{w} ||_1 = \sum_i | w_i |
$$

$$
\frac{\partial \Omega}{\partial w_i} = sign(w_i)
$$

```python
def value(self, weights):
    return self.l * np.sum(np.abs(weights))

def backward(self, weights):
    return self.l * np.sign(weights)
```

## Ridge

Also known as L2. It is a sum of squared weights and multiplied by 0.5.

$$
\Omega(\theta) = \frac{1}{2} || \mathbf{w} ||_2^2 = \frac{1}{2} \sum_i w_i^2
$$

$$
\frac{\partial \Omega}{\partial w_i} = w_i
$$

```python
def value(self, weights):
    return self.l * 0.5 * np.sum(weights**2)

def backward(self, weights):
    return self.l * weights
```

## Forward and backward pass

### Forward pass

In forward pass regularization term is ignored.

### Backward pass

There loss function have to be calculated, so $\Omega$ element is added to
loss value - it contains every weight of net. In terms of backpropagation
every layer has added $\frac{\partial \Omega}{\partial \mathbf{w}}$ to
their $\frac{\partial L}{\partial \mathbf{w}}$ - only penalty of
layer weights - not every weights in net.