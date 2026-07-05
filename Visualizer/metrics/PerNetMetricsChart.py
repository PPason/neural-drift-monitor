import numpy as np
from matplotlib import pyplot as plt

from Monitor.PerNet import PerNet
from Visualizer.metrics.MetricsChart import MetricsChart

from save_config import SAVING_DIR

class PerNetMetricsChart(MetricsChart, PerNet):

    def __init__(self, n_layers=1, cut_first_n_chunks=0, chart_filter=None, filter_attribute=None, save_chart=False, filename="metrics_per_net"):
        super().__init__(n_layers, cut_first_n_chunks, chart_filter, filter_attribute)
        self.filename = filename
        self.save_chart = save_chart

    def _create_chart(self):
        self.fig, self.ax = plt.subplots(nrows=1, ncols=3, figsize=(10, 10))

        self._init_filter()

        for n_metric in range(len(self.metrics)):
            metric_name = self.metrics_names[n_metric]

            filtered = self.chart_filter.filter(self.metrics[n_metric][self.cut_first_n_chunks:])

            self.ax[n_metric].set_title(f"{metric_name}")
            self.ax[n_metric].plot(np.arange(self.cut_first_n_chunks, len(self.metrics[n_metric])), filtered)

    def plot(self):
        self._create_chart()

        if self.save_chart:
            self.save()

    def save(self):
        self.fig.savefig(fname=f"{SAVING_DIR}/{self.filename}.{self.format}")