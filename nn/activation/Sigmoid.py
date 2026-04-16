import numpy as np
from nn.activation.ActivationFunction import ActivationFunction

class Sigmoid(ActivationFunction):

    def value(self, z):
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def backward(self, z):
        return self.value(z) * (1 - self.value(z))