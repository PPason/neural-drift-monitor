from matplotlib import pyplot as plt
from Visualizer.PerNet import PerNet
from Visualizer.kde.driftmap.DriftMapChart import DriftMapChart

class PerNetDriftMapChart(DriftMapChart, PerNet):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, windows_sizes=None, step_size=1, kernel_bandwidth='silverman', save_chart=False, filename="drift_map_per_net", show=True):
        super().__init__(n_layers, cut_first_n_chunks, kernel_bandwidth, windows_sizes, step_size, show=show)
        self.save_chart = save_chart
        self.filename = filename
        self.used_kernel_bandwidth = None
        self.values = []

    def add_weights(self, weights):
        self.values = weights

    def _create_chart(self):
        self.fig, self.ax = plt.subplots(nrows=1, ncols=1, figsize=(10, 10))

        self.ax.set_title(f"Drift map | bandwidth: {self.used_kernel_bandwidth:.3f}")
        self.ax.set_xlabel("N-th Chunk + window size")
        self.ax.set_ylabel("Magnitude")

        for i, n_window_size in enumerate(self.windows_sizes):
            self.ax.plot(self.values[i], label=f"Window size: {n_window_size}")

        self.ax.legend()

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