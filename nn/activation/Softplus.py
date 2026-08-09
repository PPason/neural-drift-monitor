import numpy as np
from nn.activation.ActivationFunction import ActivationFunction

class Softplus(ActivationFunction):

    def __init__(self):
        super().__init__()
        self.name = 'Softplus'

    def value(self, z):
        epsilon = 1e-7

        return np.log(1 + np.exp(z) + epsilon)

    def backward(self, z):
        z = np.clip(z, -500, 500)

        return 1 / (1 + np.exp(-z))