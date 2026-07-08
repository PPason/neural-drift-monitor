from matplotlib import pyplot as plt
from Monitor.PerLayer import PerLayer
from Visualizer.kde.heatmap.WeightsHeatmapChart import WeightsHeatMapChart
from save_config import SAVING_DIR

class PerLayerWeightsHeatMapChart(WeightsHeatMapChart, PerLayer):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, kernel_bandwidth='auto', save_chart=False, filename="heatmap_per_layer"):
        super().__init__(n_layers, cut_first_n_chunks, kernel_bandwidth)
        self.save_chart = save_chart
        self.filename = filename
        self.used_kernel_bandwidth = None
        self.density = None
        self.coordinates = None

    def add_weights(self, weights):
        self.density, self.used_kernel_bandwidth, self.coordinates = weights[0], weights[1], weights[2]
        self.n_layers = len(self.density)

    def _create_chart(self):
        self.fig, self.ax = plt.subplots(nrows=1, ncols=self.n_layers, figsize=(10, 10))

        for n_layer in range(self.n_layers):
            self.ax[n_layer].set_title(f"Layer {n_layer}, Density | bandwidth: {self.used_kernel_bandwidth[n_layer]:.3f}")
            self.ax[n_layer].imshow(self.density[n_layer].T, origin='lower', extent=self.coordinates[n_layer], cmap='hot')

    def plot(self):
        self._create_chart()

        if self.save_chart:
            self.save()

    def save(self):
        self.fig.savefig(fname=f"{SAVING_DIR}/{self.filename}.{self.format}")