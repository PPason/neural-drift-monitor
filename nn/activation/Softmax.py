import numpy as np
from nn.activation.ActivationFunction import ActivationFunction

class Softmax(ActivationFunction):

    def value(self, z):
        z = np.clip(z, -500, 500)
        # return TO- DO

    def backward(self, z):
        pass