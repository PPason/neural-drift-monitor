import numpy as np
from nn.loss.LossFunction import LossFunction

class SoftmaxCrossEntropy(LossFunction):

    def __init__(self):
        super().__init__()
        self.name = 'CrossEntropy'

    def _softmax(self, z):
        z = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z)

        return exp_z / (np.sum(exp_z, axis=1, keepdims=True))

    def value(self, y, y_pred):
        z = y_pred - np.max(y_pred, axis=1, keepdims=True)

        log_sum_exp = np.log(np.sum(np.exp(z), axis=1, keepdims=True))

        log_probs = z - log_sum_exp

        return -np.mean(np.sum(y * log_probs, axis=1))

    def backward(self, y, y_pred):
        return (self._softmax(y_pred) - y) / y.shape[0]