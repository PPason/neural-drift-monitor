from matplotlib import pyplot as plt
from Visualizer.PerLayer import PerLayer
from Visualizer.kde.driftmap.DriftMapChart import DriftMapChart

class PerLayerDriftMapChart(DriftMapChart, PerLayer):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, windows_sizes=None, step_size=1, kernel_bandwidth='silverman', save_chart=False, filename="drift_map_per_layer", show=True):
        super().__init__(n_layers, cut_first_n_chunks, kernel_bandwidth, windows_sizes, step_size, show=show)
        self.save_chart = save_chart
        self.filename = filename
        self.used_kernel_bandwidth = None
        self.values = None
        self.figs = []

    def add_weights(self, weights):
        self.values = weights
        self.n_layers = len(self.values)

    def _create_chart(self):
        for n_layer in range(self.n_layers):
            fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(10, 10))

            self.figs.append(fig)

            ax.set_title(f"Layer {n_layer}, Drift map | bandwidth: {self.used_kernel_bandwidth[n_layer]:.3f}")
            ax.set_xlabel("N-th Chunk + window size")
            ax.set_ylabel("Magnitude")

            for i, n_window_size in enumerate(self.windows_sizes):
                ax.plot(self.values[n_layer][i], label=f"Window size: {n_window_size}")

            ax.legend()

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