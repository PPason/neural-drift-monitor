import numpy as np
from nn.loss.LossFunction import LossFunction

class HuberLoss(LossFunction):

    def __init__(self, delta=1):
        super().__init__()
        self.delta = delta
        self.name = 'HuberLoss'

    def value(self, y, y_pred):
        return np.mean(np.where(np.abs(y_pred - y) <= self.delta,
                                0.5 * (y_pred - y) ** 2,
                                self.delta * (np.abs(y_pred - y) - 0.5 * self.delta**2))) + self.regularization.value(self.weights)

    def backward(self, y, y_pred):
        return np.where(np.abs(y_pred - y) <= self.delta,
                        (y_pred - y) / y.shape[0],
                        np.sign(y_pred - y)) / y.shape[0]