import numpy as np
from matplotlib import pyplot as plt

from Monitor.PerLayer import PerLayer
from Visualizer.metrics.MetricsChart import MetricsChart

class PerLayerMetricsChart(MetricsChart, PerLayer):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, chart_filter=None, filter_attribute=None, save_chart=False, filename="metrics_per_layer"):
        super().__init__(n_layers, cut_first_n_chunks, chart_filter, filter_attribute)
        self.fig, self.ax = None, None
        self.filename = filename
        self.save_chart = save_chart

    def _find_amount_of_layers(self):
        self.n_layers = len(self.metrics[0])

    def _create_chart(self):
        if self.n_layers is None:
            self._find_amount_of_layers()

        self._init_filter()

        self.fig, self.ax = plt.subplots(nrows=self.n_layers, ncols=4, figsize=(10, 10))

        for n_layer in range(self.n_layers):
            for n_metric in range(4):
                metric_name = self.metrics_names[n_metric]

                filtered = self.chart_filter.filter(self.metrics[n_metric][n_layer][self.cut_first_n_chunks:])

                self.ax[n_layer][n_metric].set_title(f"Layer {n_layer}, {metric_name}")
                self.ax[n_layer][n_metric].plot(np.arange(self.cut_first_n_chunks, len(self.metrics[n_metric][n_layer])), filtered)

    def plot(self):
        self._create_chart()

        if self.save_chart:
            self.save()

    def save(self):
        self.fig.savefig(fname=f"../../{self.path}/{self.filename}{self.format}")