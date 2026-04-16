import numpy as np
from nn.activation.ActivationFunction import ActivationFunction

class Relu(ActivationFunction):

    def value(self, z):
        return np.maximum(0, z)

    def backward(self, z):
        return np.where(z > 0, 1, 0)