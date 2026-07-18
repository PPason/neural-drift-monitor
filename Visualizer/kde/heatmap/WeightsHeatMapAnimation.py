from abc import abstractmethod
from Monitor.WeightsHistoryDemanding import WeightsHistoryDemanding
from Visualizer.Animation import Animation

class WeightsHeatMapAnimation(Animation, WeightsHistoryDemanding):

    def __init__(self, n_layers=None, window_size=100, cut_first_n_chunks=0, kernel_bandwidth='silverman'):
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