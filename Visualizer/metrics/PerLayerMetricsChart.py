import numpy as np
from matplotlib import pyplot as plt

from Visualizer.metrics.MetricsChart import MetricsChart

class PerLayerMetricsChart(MetricsChart):

    def __init__(self, metrics, metrics_names, cut_first_n_chunks=0):
        super().__init__(metrics, metrics_names, cut_first_n_chunks)
        self.n_layers = metrics[0].shape[0]
        self.fig, self.ax = plt.subplots(nrows=self.n_layers, ncols=len(metrics), figsize=(10, 10))

    def _create_chart(self):
        for n_layer in range(self.n_layers):
            for n_metric in range(len(self.metrics)):
                metric_name = self.metrics_names[n_metric]

                self.ax[n_layer][n_metric].set_title(f"Layer {n_layer}, {metric_name}")
                self.ax[n_layer][n_metric].plot(np.arange(self.cut_first_n_chunks, self.metrics[n_metric].shape[1]), self.metrics[n_metric][n_layer, self.cut_first_n_chunks:])

    def plot(self):
        self._create_chart()

    def save(self, filename="PerNetMetricsChart.png", path="images/metrics"):
        self.fig.savefig(fname=f"../../{path}/{filename}")