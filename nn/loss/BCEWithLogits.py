import numpy as np
from nn.loss.LossFunction import LossFunction

class BCEWithLogits(LossFunction):

    def __init__(self):
        super().__init__()
        self.name = 'BinaryCrossEntropyLogits'

    def _sigmoid(self, z):
         return 1 / (1 + np.exp(-z))

    def value(self, y, z):
        return np.mean(np.maximum(z, 0) - y * z + np.log1p(np.exp(-np.abs(z))))

    def backward(self, y, z):
        return (self._sigmoid(z) - y) / y.shape[0]