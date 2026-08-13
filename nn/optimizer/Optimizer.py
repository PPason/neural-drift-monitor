import copy
from abc import abstractmethod, ABC

class Optimizer(ABC):

    def __init__(self, learning_rate):
        self.learning_rate = learning_rate
        self.name = ''

    @abstractmethod
    def initialize(self, layer):
        pass

    @abstractmethod
    def optimize(self, layer):
        pass

    def copy(self):
        return copy.deepcopy(self)

    def apply_regularization(self, regularization, layer):
        layer.weights_grad += regularization.backward(layer.weights)