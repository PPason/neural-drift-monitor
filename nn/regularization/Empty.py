from nn.regularization.Regularization import Regularization

class Empty(Regularization):
    def __init__(self, l):
        super().__init__(l)

    def value(self, weights):
        return 0

    def backward(self, weights):
        return 0