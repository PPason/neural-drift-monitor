import numpy as np
from nn.initializer.Initializer import Initializer

class Xavier(Initializer):

    def __init__(self):
        super().__init__()
        self.name = 'Xavier'

    def initialize(self, layer, neurons_in_previous_layer, neurons_in_layer):
        rng = np.random.default_rng(seed=self.random_state)

        layer.weights = rng.normal(0,
                                         np.sqrt(2/(neurons_in_previous_layer + neurons_in_layer)),
                                    (neurons_in_previous_layer, neurons_in_layer)
                                         )
        layer.biases = np.zeros((1, neurons_in_layer))

        layer.weights_grad = np.zeros((neurons_in_previous_layer, neurons_in_layer))
        layer.biases_grad = np.zeros((1, neurons_in_layer))