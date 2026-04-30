import numpy as np
from nn.loss.LossFunction import LossFunction

class MSE(LossFunction):

    def __init__(self):
        super().__init__()
        self.name = 'MSE'

    def value(self, y, y_pred):
        return np.mean((y_pred - y)**2) + self.regularization.value(self.weights)

    def backward(self, y, y_pred):
        return 2*(y_pred - y) / y.shape[0]