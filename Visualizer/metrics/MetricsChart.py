from abc import abstractmethod

from Visualizer.Chart import Chart

class MetricsChart(Chart):

    def __init__(self, metrics, metrics_names, cut_first_n_chunks=0):
        super().__init__(cut_first_n_chunks)
        self.metrics = metrics
        self.metrics_names = metrics_names

    @abstractmethod
    def plot(self):
        pass

    @abstractmethod
    def save(self, filename, path):
        pass