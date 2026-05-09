from Visualizer.metrics.MetricsChart import MetricsChart

class PerNetMetricsChart(MetricsChart):

    def __init__(self, metrics, metrics_names, cut_first_n_chunks=0):
        super().__init__(metrics, metrics_names, cut_first_n_chunks)
        self.metrics = metrics
        self.metrics_names = metrics_names

    def plot(self):
        pass