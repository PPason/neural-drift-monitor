from abc import abstractmethod

from Visualizer.Animation import Chart

class NormsChart(Chart):

    def __init__(self, n_layers=None, cut_first_n_chunks=0):
        self.n_layers = n_layers
        super().__init__(cut_first_n_chunks)

    @abstractmethod
    def plot(self):
        pass

    @abstractmethod
    def add_weights(self, weights):
        pass