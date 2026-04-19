from abc import abstractmethod

class Optimizer:

    def __init__(self, learning_rate):
        self.learning_rate = learning_rate

    @abstractmethod
    def initialize(self, layer):
        pass

    @abstractmethod
    def optimize(self, layer):
        pass