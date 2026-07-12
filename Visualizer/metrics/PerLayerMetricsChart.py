from matplotlib import pyplot as plt
from Monitor.PerLayer import PerLayer
from Visualizer.metrics.MetricsChart import MetricsChart

class PerLayerMetricsChart(MetricsChart, PerLayer):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, chart_filter=None, filter_attribute=None, save_chart=False, filename="metrics_per_layer"):
        super().__init__(n_layers, cut_first_n_chunks, chart_filter, filter_attribute)
        self.filename = filename
        self.save_chart = save_chart
        self.figs = []

    def _find_amount_of_layers(self):
        self.n_layers = len(self.metrics[0])

    def _create_chart(self):
        if self.n_layers is None:
            self._find_amount_of_layers()

        self._init_filter()

        for n_layer in range(self.n_layers):
           fig, ax = plt.subplots(nrows=2, ncols=1, figsize=(10, 10))

           fig.suptitle(f"Layer {n_layer}")

           self.figs.append(fig)

           velocities = self.metrics[0][n_layer][self.cut_first_n_chunks:]
           accelerations = self.metrics[1][n_layer][self.cut_first_n_chunks:]
           ema_velocities = self.metrics[2][n_layer][self.cut_first_n_chunks:]
           ema_accelerations = self.metrics[3][n_layer][self.cut_first_n_chunks:]

           filtered_velocities = self.chart_filter.filter(velocities)
           filtered_accelerations = self.chart_filter.filter(accelerations)

           ax[0].plot(filtered_velocities, label="velocity")
           ax[0].plot(ema_velocities, label="ema velocity (alpha=0.05)")

           ax[0].set_xlabel("N chunk")
           ax[0].set_ylabel("Velocity/EMA velocity")
           ax[0].legend()

           ax[1].plot(filtered_accelerations, label="acceleration")
           ax[1].plot(ema_accelerations, label="ema acceleration (alpha=0.05)")

           ax[1].set_xlabel("N chunk")
           ax[1].set_ylabel("Acceleration/EMA acceleration")
           ax[1].legend()

    def plot(self):
        self._create_chart()

        if self.save_chart:
            self.save()

    def save(self):
        from save_config import SAVING_DIR
        for n_layer in range(self.n_layers):
            self.figs[n_layer].savefig(fname=f"{SAVING_DIR}/{self.filename}{n_layer}{self.format}")