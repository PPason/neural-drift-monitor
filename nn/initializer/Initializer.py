from abc import abstractmethod

class Initializer:

    def __init__(self, neurons_in_previous_layer, neurons_in_layer):
        self.neurons_in_previous_layer = neurons_in_previous_layer
        self.neurons_in_layer = neurons_in_layer

    @abstractmethod
    def initialize(self, layer):
        pass