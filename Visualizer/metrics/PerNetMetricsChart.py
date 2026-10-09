from matplotlib import pyplot as plt
from Visualizer.PerNet import PerNet
from Visualizer.metrics.MetricsChart import MetricsChart

class PerNetMetricsChart(MetricsChart, PerNet):

    def __init__(self, n_layers=1, cut_first_n_chunks=0, save_chart=False, filename="metrics_per_net", show=True):
        super().__init__(n_layers, cut_first_n_chunks, show=show)
        self.filename = filename
        self.save_chart = save_chart

    def _create_chart(self):
        self.fig, self.ax = plt.subplots(nrows=2, ncols=1, figsize=(10, 10))

        self.fig.suptitle(f"Net")

        velocities = self.metrics[0][self.cut_first_n_chunks:]
        accelerations = self.metrics[1][self.cut_first_n_chunks:]
        ema_velocities = self.metrics[2][self.cut_first_n_chunks:]
        ema_accelerations = self.metrics[3][self.cut_first_n_chunks:]

        self.ax[0].plot(velocities, label="velocity")
        self.ax[0].plot(ema_velocities, label="ema velocity (alpha=0.05)")

        self.ax[0].set_xlabel("N chunk")
        self.ax[0].set_ylabel("Velocity/EMA velocity")
        self.ax[0].legend()

        self.ax[1].plot(accelerations, label="acceleration")
        self.ax[1].plot(ema_accelerations, label="ema acceleration (alpha=0.05)")

        self.ax[1].set_xlabel("N chunk")
        self.ax[1].set_ylabel("Acceleration/EMA acceleration")
        self.ax[1].legend()

    def plot(self):
        self._create_chart()

        try:
            if self.save_chart:
                self.save()

            if self.show:
                plt.show()
        finally:
            plt.close(self.fig)

    def save(self):
        from save_config import SAVING_DIR
        self.fig.savefig(fname=f"{SAVING_DIR}/{self.filename}{self.format}")