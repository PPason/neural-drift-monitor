from nn.regularization.Regularization import Regularization

class Empty(Regularization):
    def __init__(self, l):
        super().__init__(l)

    def get(self, weights):
        return 0

    def derivative(self, weights):
        return 0