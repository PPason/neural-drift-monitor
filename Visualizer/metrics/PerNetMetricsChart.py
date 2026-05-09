from Visualizer.metrics.MetricsChart import MetricsChart

class PerNetMetricsChart(MetricsChart):

    def __init__(self, metrics, metrics_names):
        super().__init__(metrics, metrics_names)
        self.metrics = metrics
        self.metrics_names = metrics_names

    def plot(self):
        pass