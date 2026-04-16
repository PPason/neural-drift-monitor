from abc import abstractmethod

class Optimizer:

    def __init__(self, learning_rate):
        self.learning_rate = learning_rate

    @abstractmethod
    def optimize(self, layers):
        pass