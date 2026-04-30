import numpy as np
from nn.loss.LossFunction import LossFunction

class MAE(LossFunction):

    def __init__(self):
        super().__init__()
        self.name = 'MAE'

    def value(self, y, y_pred):
        return np.mean(np.abs(y_pred - y)) + self.regularization.value(self.weights)

    def backward(self, y, y_pred):
        return np.sign(y_pred - y) / y.shape[0]