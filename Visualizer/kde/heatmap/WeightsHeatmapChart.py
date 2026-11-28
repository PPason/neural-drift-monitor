from abc import abstractmethod
from Visualizer.Chart import Chart

class WeightsHeatMapChart(Chart):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, kernel_bandwidth='silverman', show=True):
        super().__init__(cut_first_n_chunks, show=show)
        self.n_layers = n_layers
        self.kernel_bandwidth = kernel_bandwidth

    @abstractmethod
    def plot(self):
        pass

    @abstractmethod
    def save(self):
        pass