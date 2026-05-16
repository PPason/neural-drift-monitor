from abc import abstractmethod

from Visualizer.Chart import Chart

class MetricsChart(Chart):

    def __init__(self, n_layers=None, cut_first_n_chunks=0):
        super().__init__(cut_first_n_chunks)
        self.n_layers = n_layers
        self.metrics_names = ["Velocity", "Acceleration", "Cosine similarity", "EMA velocity"]
        self.metrics = None

    def set_metrics(self, metrics):
        self.metrics = metrics

    @abstractmethod
    def plot(self):
        pass

    @abstractmethod
    def save(self, filename, path):
        pass