from matplotlib import pyplot as plt
from Visualizer.PerLayer import PerLayer
from Visualizer.metrics.MetricsChart import MetricsChart

class PerLayerMetricsChart(MetricsChart, PerLayer):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, save_chart=False, filename="metrics_per_layer", show=True):
        super().__init__(n_layers, cut_first_n_chunks, show=show)
        self.filename = filename
        self.save_chart = save_chart
        self.figs = []

    def _find_amount_of_layers(self):
        self.n_layers = len(self.metrics[0])

    def _create_chart(self):
        if self.n_layers is None:
            self._find_amount_of_layers()

        for n_layer in range(self.n_layers):
           fig, ax = plt.subplots(nrows=2, ncols=1, figsize=(10, 10))

           fig.suptitle(f"Layer {n_layer}")

           self.figs.append(fig)

           velocities = self.metrics[0][n_layer][self.cut_first_n_chunks:]
           accelerations = self.metrics[1][n_layer][self.cut_first_n_chunks:]
           ema_velocities = self.metrics[2][n_layer][self.cut_first_n_chunks:]
           ema_accelerations = self.metrics[3][n_layer][self.cut_first_n_chunks:]

           ax[0].plot(velocities, label="velocity")
           ax[0].plot(ema_velocities, label="ema velocity (alpha=0.05)")

           ax[0].set_xlabel("N chunk")
           ax[0].set_ylabel("Velocity/EMA velocity")
           ax[0].legend()

           ax[1].plot(accelerations, label="acceleration")
           ax[1].plot(ema_accelerations, label="ema acceleration (alpha=0.05)")

           ax[1].set_xlabel("N chunk")
           ax[1].set_ylabel("Acceleration/EMA acceleration")
           ax[1].legend()

    def plot(self):
        self._create_chart()

        try:
            if self.save_chart:
                self.save()

            if self.show:
                plt.show()
        finally:
            for n_layer in range(self.n_layers):
                plt.close(self.figs[n_layer])

    def save(self):
        from save_config import SAVING_DIR
        for n_layer in range(self.n_layers):
            self.figs[n_layer].savefig(fname=f"{SAVING_DIR}/{self.filename}{n_layer}{self.format}")