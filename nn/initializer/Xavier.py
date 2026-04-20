import numpy as np
from nn.initializer.Initializer import Initializer

class Xavier(Initializer):

    def __init__(self, neurons_in_previous_layer, neurons_in_layer):
        super().__init__(neurons_in_previous_layer, neurons_in_layer)

    def initialize(self, layer):
        layer.weights = np.random.normal(0,
                                         np.sqrt(1/self.neurons_in_previous_layer),
                                         (self.neurons_in_previous_layer, self.neurons_in_layer)
                                         )
        layer.biases = np.zeros((1, self.neurons_in_layer))