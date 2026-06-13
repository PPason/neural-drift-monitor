from abc import abstractmethod

from Visualizer.Chart import Chart
from Visualizer.utils.filters.EmptyFilter import EmptyFilter
from Visualizer.utils.filters.GaussianFilter import GaussianFilter
from Visualizer.utils.filters.MedianFilter import MedianFilter

class MetricsChart(Chart):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, chart_filter=None, filter_attribute=None, path="saved/charts/metrics"):
        super().__init__(cut_first_n_chunks)
        self.n_layers = n_layers
        self.metrics_names = ["Velocity", "Acceleration", "Cosine similarity", "EMA velocity"]
        self.metrics = None
        self.chart_filter = chart_filter
        self.filter_attribute = filter_attribute
        self.path = path

    def set_metrics(self, metrics):
        self.metrics = metrics

    def _init_filter(self):
        match self.chart_filter:
            case "gaussian":
                self.chart_filter = GaussianFilter(self.filter_attribute)
            case "median":
                self.chart_filter = MedianFilter(self.filter_attribute)
            case _:
                self.chart_filter = EmptyFilter(self.filter_attribute)

    @abstractmethod
    def plot(self):
        pass

    @abstractmethod
    def save(self):
        pass