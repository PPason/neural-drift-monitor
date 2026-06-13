from abc import abstractmethod

from Monitor.WeightsHistoryDemanding import WeightsHistoryDemanding
from Visualizer.Animation import Animation

class WeightsHeatMapAnimation(Animation, WeightsHistoryDemanding):

    def __init__(self, n_layers=None, window_size=100, cut_first_n_chunks=0, bandwidth=0.5, path="saved/animations/heatmaps"):
        super().__init__(cut_first_n_chunks)
        self.n_layers = n_layers
        self.bandwidth = bandwidth
        self.window_size = window_size
        self.path = path

    @abstractmethod
    def plot(self):
        pass

    @abstractmethod
    def save(self):
        pass