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
        prob = self._softmax(y_pred)

        epsilon = 1e-7

        log_probs = np.log(prob + epsilon)

        return -np.mean(np.sum(y * log_probs, axis=1))

    def backward(self, y, y_pred):
        prob = self._softmax(y_pred)

        return (prob - y) / y.shape[0]