import numpy as np
from nn.activation.ActivationFunction import ActivationFunction

class Sigmoid(ActivationFunction):

    def __init__(self):
        super().__init__()
        self.name = 'Sigmoid'

    def value(self, z):
        # z = np.clip(z, -500, 500)

        return 1 / (1 + np.exp(-z))

    def backward(self, z):
        sigmoid = self.value(z)

        return sigmoid * (1 - sigmoid)