from abc import abstractmethod

from Monitor.WeightsHistoryDemanding import WeightsHistoryDemanding
from Visualizer.Animation import Animation

class WeightsHeatMapAnimation(Animation, WeightsHistoryDemanding):

    def __init__(self, n_layers=None, windows_size=100, cut_first_n_chunks=0, bandwidth=0.5):
        super().__init__(cut_first_n_chunks)
        self.n_layers = n_layers
        self.bandwidth = bandwidth
        self.windows_size = windows_size

    @abstractmethod
    def plot(self):
        pass

    @abstractmethod
    def save(self, filename, path):
        pass