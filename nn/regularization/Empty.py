from nn.regularization.Regularization import Regularization

class Empty(Regularization):
    def __init__(self, l=0):
        super().__init__(l)
        self.name = 'Empty (no regularization)'

    def value(self, weights):
        return 0

    def backward(self, weights):
        return 0