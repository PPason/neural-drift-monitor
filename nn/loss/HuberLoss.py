import numpy as np
from nn.loss.LossFunction import LossFunction

class HuberLoss(LossFunction):

    def __init__(self, delta):
        super().__init__()
        self.delta = delta

    def value(self, y, y_pred):
        return np.where(np.abs(y - y_pred) <= self.delta,
                        0.5 * np.mean((y - y_pred)**2),
                        np.mean(self.delta * np.abs(y - y_pred) - 0.5 * self.delta))

    def backward(self, y, y_pred):
        return np.where(np.abs(y - y_pred) <= self.delta,
                        y_pred - y,
                        np.sign(y_pred - y))