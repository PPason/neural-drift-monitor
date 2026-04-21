from abc import abstractmethod

class Initializer:

    def __init__(self):
        self.name = ''

    @abstractmethod
    def initialize(self, layer, neurons_in_previous_layer, neurons_in_layer):
        pass