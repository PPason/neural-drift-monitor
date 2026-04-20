import numpy as np
from nn.activation.ActivationFunction import ActivationFunction

class LeakyRelu(ActivationFunction):

    def __init__(self):
        self.alpha = 0.01

    def value(self, z):
        return np.maximum(self.alpha * z, z)

    def backward(self, z):
        return np.where(z > 0, 1, self.alpha)