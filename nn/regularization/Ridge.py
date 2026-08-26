from nn.regularization.Regularization import Regularization
import numpy as np

class Ridge(Regularization):
    def __init__(self, l=0.001):
        super().__init__(l)
        self.name = 'Ridge'

    def value(self, weights):
        return self.l * 0.5 * np.sum(weights**2)

    def backward(self, weights):
        return self.l * weights