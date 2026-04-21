import numpy as np
from nn.activation.ActivationFunction import ActivationFunction

class LeakyRelu(ActivationFunction):

    def __init__(self, alpha=0.01):
        super().__init__()
        self.name = 'LeakyReLu'
        self.alpha = alpha

    def value(self, z):
        return np.maximum(self.alpha * z, z)

    def backward(self, z):
        return np.where(z > 0, 1, self.alpha)