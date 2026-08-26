from abc import abstractmethod, ABC

class ActivationFunction(ABC):

    def __init__(self):
        self.name = ''

    @abstractmethod
    def value(self, z):
        pass

    @abstractmethod
    def backward(self, z):
        pass