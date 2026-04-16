from nn.regularization.Regularization import Regularization
import numpy as np

class Ridge(Regularization):
    def __init__(self, l):
        super().__init__(l)

    def get(self, weights):
        return self.l * np.sum(weights**2)

    def derivative(self, weights):
        return 2 * self.l * weights