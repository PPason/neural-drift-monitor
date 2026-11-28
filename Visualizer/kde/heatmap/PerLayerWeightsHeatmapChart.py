from matplotlib import pyplot as plt
from Visualizer.PerLayer import PerLayer
from Visualizer.kde.heatmap.WeightsHeatmapChart import WeightsHeatMapChart

class PerLayerWeightsHeatMapChart(WeightsHeatMapChart, PerLayer):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, kernel_bandwidth='silverman', save_chart=False, filename="heatmap_per_layer", show=True):
        super().__init__(n_layers, cut_first_n_chunks, kernel_bandwidth, show=show)
        self.save_chart = save_chart
        self.filename = filename
        self.used_kernel_bandwidth = None
        self.density = None
        self.coordinates = None
        self.figs = []

    def add_weights(self, weights):
        self.density, self.used_kernel_bandwidth, self.coordinates = weights[0], weights[1], weights[2]
        self.n_layers = len(self.density)

    def _create_chart(self):
        for n_layer in range(self.n_layers):
            fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(10, 10))

            self.figs.append(fig)

            ax.set_title(f"Layer {n_layer}, Density | bandwidth: {self.used_kernel_bandwidth[n_layer]:.3f}")
            ax.imshow(self.density[n_layer].T, origin='lower', extent=self.coordinates[n_layer], cmap='hot')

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