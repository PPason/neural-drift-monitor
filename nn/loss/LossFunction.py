from abc import abstractmethod, ABC

class LossFunction(ABC):

    def __init__(self):
        self.name = ''

    @abstractmethod
    def value(self, y, y_pred):
        pass

    @abstractmethod
    def backward(self, y, y_pred):
        pass