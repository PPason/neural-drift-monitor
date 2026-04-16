import numpy as np
from nn.activation.ActivationFunction import ActivationFunction

class Tanh(ActivationFunction):

    def value(self, z):
        return np.tanh(z)

    def backward(self, z):
        return 4/(np.exp(z) + np.exp(-z))**2