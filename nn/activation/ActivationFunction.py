from abc import abstractmethod

class ActivationFunction:

    def __init__(self):
        self.name = ''

    @abstractmethod
    def value(self, z):
        pass

    @abstractmethod
    def backward(self, z):
        pass