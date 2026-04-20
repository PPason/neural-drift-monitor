import numpy as np
from nn.loss.LossFunction import LossFunction

class MAE(LossFunction):

    def value(self, y, y_pred):
        return np.mean(np.abs(y_pred - y))

    def backward(self, y, y_pred):
        return np.sign(y_pred - y)