from abc import abstractmethod

class LossFunction:

    def __init__(self):
        self.errors = []
        self.name = ''
        # for regularization
        self.weights = []
        self.regularization = None

    @abstractmethod
    def value(self, y, y_pred):
        pass

    @abstractmethod
    def backward(self, y, y_pred):
        pass

    def set_weights(self, weights):
        self.weights = weights

    def set_regularization(self, regularization):
        self.regularization = regularization