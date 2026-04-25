from nn.regularization.Regularization import Regularization
import numpy as np

class Lasso(Regularization):
    def __init__(self, l=0.001):
        super().__init__(l)
        self.name = 'Lasso'

    def value(self, weights):
        return self.l * np.sum(np.abs(weights))

    def backward(self, weights):
        return self.l * np.sign(weights)