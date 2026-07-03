from abc import abstractmethod

from Monitor.WeightsHistoryDemanding import WeightsHistoryDemanding
from Visualizer.Chart import Chart

class DistanceChart(Chart, WeightsHistoryDemanding):

    def __init__(self, n_layers=None, window_size=100, kernel_bandwidth=0.5, cut_first_n_chunks=0):
        super().__init__(cut_first_n_chunks)
        self.n_layers = n_layers
        self.kernel_bandwidth = kernel_bandwidth
        self.window_size = window_size

    @abstractmethod
    def plot(self):
        pass

    @abstractmethod
    def save(self):
        pass