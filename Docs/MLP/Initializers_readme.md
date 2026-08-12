# Navigation

-> [MLP](../MLP_readme.md)

# Initializers

Both for Xavier and He initializations biases as initialized as 0.

## He

Weights are initialized as follows:

$$
N(0, \sqrt{\frac{2}{n_{in}}})
$$

```python
def initialize(self, layer, neurons_in_previous_layer, neurons_in_layer):
    rng = np.random.default_rng(seed=self.random_state)

    layer.weights = rng.normal(0,
                                np.sqrt(2/neurons_in_previous_layer),
                               (neurons_in_previous_layer, neurons_in_layer)
                               )
    layer.biases = np.zeros((1, neurons_in_layer))

    layer.weights_grad = np.zeros((neurons_in_previous_layer, neurons_in_layer))
    layer.biases_grad = np.zeros((1, neurons_in_layer))
```

## Xavier

Weights are initialized as follows:

$$
N(0, \sqrt{\frac{2}{n_{in} + n_{out}}})
$$

```python
def initialize(self, layer, neurons_in_previous_layer, neurons_in_layer):
    rng = np.random.default_rng(seed=self.random_state)

    layer.weights = rng.normal(0,
                               np.sqrt(2/(neurons_in_previous_layer + neurons_in_layer)),
                              (neurons_in_previous_layer, neurons_in_layer)
                              )
    layer.biases = np.zeros((1, neurons_in_layer))

    layer.weights_grad = np.zeros((neurons_in_previous_layer, neurons_in_layer))
    layer.biases_grad = np.zeros((1, neurons_in_layer))
```