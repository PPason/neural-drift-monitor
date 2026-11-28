from matplotlib import pyplot as plt
from Visualizer.PerNet import PerNet
from Visualizer.kde.heatmap.WeightsHeatmapChart import WeightsHeatMapChart

class PerNetWeightsHeatMapChart(WeightsHeatMapChart, PerNet):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, kernel_bandwidth='silverman', save_chart=False, filename="heatmap_per_net", show=True):
        super().__init__(n_layers, cut_first_n_chunks, kernel_bandwidth, show=show)
        self.save_chart = save_chart
        self.filename = filename
        self.used_kernel_bandwidth = None
        self.density = None
        self.coordinates = None

    def add_weights(self, weights):
        self.density, self.used_kernel_bandwidth, self.coordinates = weights[0], weights[1], weights[2]

    def _create_chart(self):
        self.fig, self.ax = plt.subplots(nrows=1, ncols=1, figsize=(10, 10))

        self.ax.set_title(f"Density | bandwidth: {self.used_kernel_bandwidth:.3f}")
        self.ax.imshow(self.density.T, origin='lower', extent=self.coordinates, cmap='hot')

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