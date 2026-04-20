from abc import abstractmethod

class Initializer:

    @abstractmethod
    def initialize(self, layer, neurons_in_previous_layer, neurons_in_layer):
        pass