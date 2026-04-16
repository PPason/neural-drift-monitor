from abc import abstractmethod

class Regularization:
    def __init__(self, l):
        self.l = l

    @abstractmethod
    def get(self, weights):
        pass

    @abstractmethod
    def derivative(self, weights):
        pass