from abc import abstractmethod

from Monitor.WeightsHistoryDemanding import WeightsHistoryDemanding
from Visualizer.Chart import Chart

class WeightsHeatMapChart(Chart, WeightsHistoryDemanding):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, bandwidth=0.5, path="saved/charts/heatmaps"):
        super().__init__(cut_first_n_chunks)
        self.n_layers = n_layers
        self.bandwidth = bandwidth
        self.path = path

    @abstractmethod
    def plot(self):
        pass

    @abstractmethod
    def save(self):
        pass