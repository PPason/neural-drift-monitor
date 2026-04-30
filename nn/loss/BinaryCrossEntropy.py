import numpy as np
from nn.loss.LossFunction import LossFunction

class BinaryCrossEntropy(LossFunction):

    def __init__(self):
        super().__init__()
        self.name = 'BinaryCrossEntropy'

    def value(self, y, y_pred):
        epsilon = 1e-7
        return -1 * np.mean(y*np.log(y_pred + epsilon) + (1 - y) * np.log(1 - y_pred + epsilon)) + self.regularization.value(self.weights)

    def backward(self, y, y_pred):
        epsilon = 1e-7
        y_pred = np.clip(y_pred, epsilon, 1.0 - epsilon)
        return -1 * (y/y_pred - (1 - y)/(1 - y_pred)) / y.shape[0]