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
        self.fig, self.ax = plt.subplots(nrows=2, ncols=1, figsize=(10, 10))

        self.fig.suptitle(f"Net")

        self._init_filter()

        velocities = self.metrics[0][self.cut_first_n_chunks:]
        accelerations = self.metrics[1][self.cut_first_n_chunks:]
        ema_velocities = self.metrics[2][self.cut_first_n_chunks:]
        ema_accelerations = self.metrics[3][self.cut_first_n_chunks:]

        filtered_velocities = self.chart_filter.filter(velocities)
        filtered_accelerations = self.chart_filter.filter(accelerations)

        self.ax[0].plot(filtered_velocities, label="velocity")
        self.ax[0].plot(ema_velocities, label="ema velocity (alpha=0.1)")

        self.ax[0].set_xlabel("N chunk")
        self.ax[0].set_ylabel("Velocity/EMA velocity")
        self.ax[0].legend()

        self.ax[1].plot(filtered_accelerations, label="acceleration")
        self.ax[1].plot(ema_accelerations, label="ema acceleration (alpha=0.1)")

        self.ax[1].set_xlabel("N chunk")
        self.ax[1].set_ylabel("Acceleration/EMA acceleration")
        self.ax[1].legend()

    def plot(self):
        self._create_chart()

        if self.save_chart:
            self.save()

    def save(self):
        self.fig.savefig(fname=f"{SAVING_DIR}/{self.filename}.{self.format}")