from nn.regularization.Regularization import Regularization
import numpy as np

class Lasso(Regularization):
    def __init__(self, l):
        super().__init__(l)

    def get(self, weights):
        return self.l * np.sum(np.abs(weights))

    def derivative(self, weights):
        return self.l * np.sign(weights)