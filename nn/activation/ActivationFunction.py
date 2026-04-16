from abc import abstractmethod

class ActivationFunction:

    @abstractmethod
    def value(self, z):
        pass

    @abstractmethod
    def backward(self, z):
        pass