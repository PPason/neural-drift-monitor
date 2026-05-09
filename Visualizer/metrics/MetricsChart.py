from abc import abstractmethod

from Visualizer.Animation import Chart

class MetricsChart(Chart):

    def __init__(self, metrics, metrics_names, cut_first_n_chunks=0):
        self.metrics = metrics
        self.metrics_names = metrics_names
        super().__init__(cut_first_n_chunks)

    @abstractmethod
    def plot(self):
        pass