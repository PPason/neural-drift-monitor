from abc import abstractmethod

from Visualizer.Chart import Chart
from Visualizer.utils.filters.EmptyFilter import EmptyFilter
from Visualizer.utils.filters.GaussianFilter import GaussianFilter
from Visualizer.utils.filters.MedianFilter import MedianFilter

class MetricsChart(Chart):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, chart_filter=None):
        super().__init__(cut_first_n_chunks)
        self.n_layers = n_layers
        self.metrics_names = ["Velocity", "Acceleration", "Cosine similarity", "EMA velocity"]
        self.metrics = None
        self.chart_filter = chart_filter

    def set_metrics(self, metrics):
        self.metrics = metrics

    def _init_filter(self):
        match self.chart_filter:
            case "gaussian":
                self.chart_filter = GaussianFilter()
            case "median":
                self.chart_filter = MedianFilter()
            case _:
                self.chart_filter = EmptyFilter()

    @abstractmethod
    def plot(self):
        pass

    @abstractmethod
    def save(self, filename, path):
        pass