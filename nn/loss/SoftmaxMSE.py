from nn.loss.LossFunction import LossFunction
import numpy as np

class SoftmaxMSE(LossFunction):

    def __init__(self):
        super().__init__()
        self.name = 'MSEWithSoftmax'

    def _softmax(self, z):
        z = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z)

        return exp_z / (np.sum(exp_z, axis=1, keepdims=True))

    def value(self, y, y_pred):
        prob = self._softmax(y_pred)

        return np.mean((prob - y)**2)

    def backward(self, y, y_pred):
        prob = self._softmax(y_pred)

        V = (2.0 / y.shape[0]) * (prob - y)

        sum_V_S = np.sum(V * prob, axis=1, keepdims=True)

        return prob * (V - sum_V_S)