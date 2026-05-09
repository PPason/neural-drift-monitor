from abc import abstractmethod

class NormsChart:

    def __init__(self, n_layers=None, cut_first_n_chunks=0):
        self.n_layers = n_layers
        self.cut_first_n_chunks = cut_first_n_chunks

    @abstractmethod
    def plot(self):
        pass

    @abstractmethod
    def add_weights(self, weights):
        pass