import numpy as np
from nn.activation.ActivationFunction import ActivationFunction

class ReLu(ActivationFunction):

    def __init__(self):
        super().__init__()
        self.name = 'ReLu'

    def value(self, z):
        return np.maximum(0, z)

    def backward(self, z):
        return np.where(z > 0, 1, 0)