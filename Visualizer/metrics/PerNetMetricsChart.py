import numpy as np
from matplotlib import pyplot as plt

from Monitor.PerNet import PerNet
from Visualizer.metrics.MetricsChart import MetricsChart

class PerNetMetricsChart(MetricsChart, PerNet):

    def __init__(self, n_layers=1, cut_first_n_chunks=0, chart_filter=None):
        super().__init__(n_layers, cut_first_n_chunks, chart_filter)

        self.fig, self.ax = plt.subplots(nrows=1, ncols=4, figsize=(10, 10))

    def _create_chart(self):
        self._init_filter()

        for n_metric in range(len(self.metrics)):
            metric_name = self.metrics_names[n_metric]

            print(self.metrics[n_metric])

            filtered = self.chart_filter.filter(self.metrics[n_metric][self.cut_first_n_chunks:])

            self.ax[n_metric].set_title(f"{metric_name}")
            self.ax[n_metric].plot(np.arange(self.cut_first_n_chunks, len(self.metrics[n_metric])), filtered)

    def plot(self):
        self._create_chart()

    def save(self, filename="PerNetMetricsChart.png", path="images/metrics"):
        self.fig.savefig(fname=f"../../{path}/{filename}")