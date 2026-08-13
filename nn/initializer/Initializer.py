from abc import abstractmethod, ABC

class Initializer(ABC):

    def __init__(self):
        self.name = ''
        self.random_state = None

    @abstractmethod
    def initialize(self, layer, neurons_in_previous_layer, neurons_in_layer):
        pass

    def set_random_state(self, random_state):
        self.random_state = random_state