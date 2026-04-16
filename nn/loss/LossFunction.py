from abc import abstractmethod

class LossFunction:

    @abstractmethod
    def value(self, y, y_pred):
        pass