import numpy as np
from nn.loss.LossFunction import LossFunction

class SoftmaxCrossEntropy(LossFunction):

    def __init__(self):
        super().__init__()
        self.name = 'CrossEntropyWithSoftmax'

    def _softmax(self, z):
        return np.exp(z) / np.sum(np.exp(z), axis=1, keepdims=True)

    def value(self, y, y_pred):
        y_pred = self._softmax(y_pred)
        epsilon = 1e-7

        return -1 * np.mean(y * np.log(y_pred + epsilon)) + self.regularization.value(self.weights)

    def backward(self, y, y_pred):
        y_pred = self._softmax(y_pred)

        return (y_pred - y) / y.shape[0]