from abc import abstractmethod

class LossFunction:

    def __init__(self):
        self.errors = []
        self.name = ''

    @abstractmethod
    def value(self, y, y_pred):
        pass

    @abstractmethod
    def backward(self, y, y_pred):
        pass