# Navigation

-> [MLP](../MLP_readme.md)

# Activation functions

## ReLU

### forward pass

$$
f(x) = \max(0, x) = 
\begin{cases} 
x & \text{dla } x > 0 \\ 
0 & \text{dla } x \le 0 
\end{cases}
$$

```python
def value(self, z):
    return np.maximum(0, z)
```

### backward pass

$$
\frac{d f}{d x} = 
\begin{cases} 
1 & \text{dla } x > 0 \\ 
0 & \text{dla } x \le 0 
\end{cases}
$$

$$
\lim_{x->0^-} \frac{d f}{d x} = 0
$$

$$
\lim_{x->0^+} \frac{d f}{d x} = 1
$$

Therefore: 

$$
\frac{d f(0)}{d x} = 0
$$

```python
def backward(self, z):
    return np.where(z > 0, 1, 0)
```

## LeakyReLU

### forward pass

$$
f(x) = \max(x \alpha, x) = 
\begin{cases} 
x & \text{dla } x > 0 \\ 
x \alpha & \text{dla } x \le 0 
\end{cases}
$$

```python
def value(self, z):
    return np.maximum(self.alpha * z, z)
```

### backward pass

$$
\frac{\partial f}{\partial x} = 
\begin{cases} 
1 & \text{dla } x > 0 \\ 
\alpha & \text{dla } x \le 0 
\end{cases}
$$

$$
\lim_{x->0^-} \frac{d f}{d x} = 0
$$

$$
\lim_{x->0^+} \frac{d f}{d x} = \alpha
$$

Therefore: 

$$
\frac{d f(0)}{d x} = \alpha
$$

```python
def backward(self, z):
    return np.where(z > 0, 1, self.alpha)
```

## Tanh

### forward pass

$$
f(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}
$$

```python
def value(self, z):
    return np.tanh(z)
```

### backward pass

$$
\frac{dl f}{d x} = 1 - \tanh^2(x)
$$

```python
def backward(self, z):
    return 1 - np.tanh(z)**2
```

## Sigmoid

### forward pass

$$
\sigma (x) = \frac{1}{1 + e^{-x}}
$$

```python
def value(self, z):
    z = np.clip(z, -500, 500)
        
    return 1 / (1 + np.exp(-z))
```

### backward pass

$$
\frac{d \sigma(x)}{dx} = \sigma(x) * (1 - \sigma(x))
$$

```python
def backward(self, z):
    sigmoid = self.value(z)
        
    return sigmoid * (1 - sigmoid)
```

## Softplus

### forward pass

$$
f(x) = \ln (1+e^x)
$$

```python
def value(self, z):
    epsilon = 1e-7
    
    return np.log(1 + np.exp(z) + epsilon)
```

### backward pass

$$
\frac{d f}{d x} =
\frac{e^{x}}{1+e^{x}} =
\frac{e^x}{e^x(e^{-x}+1)} =
\frac{1}{1 + e^{-x}} = \sigma(x)
$$

```python
def backward(self, z):
    z = np.clip(z, -500, 500)

    return 1 / (1 + np.exp(-z))
```

## Linear

Also known as Identity.

### forward pass

$$
f(x) = x
$$

```python
def value(self, z):
    return z
```

### backward pass

$$
f(x) = 1
$$

```python
def backward(self, z):
    return 1
```

## Sotfmax

It cannot be set directly. It is fused into Cross Entropy loss function
in class SoftmaxCrossEntropy.

### forward pass

$$
S_i = \frac{e^{z_i}}{\sum_{j=1}^K e^{j_i}}
$$

```python
def _softmax(self, z):
    z = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z)

    return exp_z / (np.sum(exp_z, axis=1, keepdims=True))

def value(self, y, y_pred):
    prob = self._softmax(y_pred)

    log_probs = np.log(np.clip(prob, 1e-12, 1.0))

    return -np.mean(np.sum(y * log_probs, axis=1))

```

### backward pass

Is not calculated directly. Rather simplification of derivative is ued.

```python
def backward(self, y, y_pred):
    prob = self._softmax(y_pred)

    return (prob - y) / y.shape[0]
```