from abc import abstractmethod

class MetricsChart:

    def __init__(self, metrics, metrics_names):
        self.metrics = metrics
        self.metrics_names = metrics_names

    @abstractmethod
    def plot(self):
        pass