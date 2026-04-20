from abc import abstractmethod

class Optimizer:

    def __init__(self, learning_rate):
        self.learning_rate = learning_rate
        self.clip_threshold = 0.1

    @abstractmethod
    def initialize(self, layer):
        pass

    @abstractmethod
    def optimize(self, layer):
        pass

    @abstractmethod
    def clip(self):
        pass