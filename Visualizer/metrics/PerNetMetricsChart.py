import numpy as np
from matplotlib import pyplot as plt

from Visualizer.metrics.MetricsChart import MetricsChart

class PerNetMetricsChart(MetricsChart):

    def __init__(self, metrics, metrics_names, cut_first_n_chunks=0):
        super().__init__(metrics, metrics_names, cut_first_n_chunks)

        self.fig, self.ax = plt.subplots(nrows=1, ncols=len(metrics), figsize=(10, 10))

    def _create_chart(self):
        for n_metric in range(len(self.metrics)):
            metric_name = self.metrics_names[n_metric]

            #print(self.metrics[n_metric].shape)
            #print(np.arange(self.cut_first_n_chunks, self.metrics[n_metric].shape[1]).shape)

            self.ax[n_metric].set_title(f"{metric_name}")
            self.ax[n_metric].plot(np.arange(self.cut_first_n_chunks, self.metrics[n_metric].shape[1]), self.metrics[n_metric][:, self.cut_first_n_chunks:].T)

    def plot(self):
        self._create_chart()

    def save(self, filename="PerNetMetricsChart.png", path="images/metrics"):
        self.fig.savefig(fname=f"../../{path}/{filename}")