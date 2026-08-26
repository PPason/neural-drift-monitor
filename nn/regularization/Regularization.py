import copy
from abc import abstractmethod, ABC

class Regularization(ABC):
    def __init__(self, l):
        self.l = l
        self.name = ''

    @abstractmethod
    def value(self, weights):
        pass

    @abstractmethod
    def backward(self, weights):
        pass

    def copy(self):
        return copy.deepcopy(self)