from matplotlib import pyplot as plt
from sklearn.decomposition import PCA
from sklearn.neighbors import KernelDensity

from Monitor.PerNet import PerNet
from Visualizer.kde.heatmap.WeightsHeatmap import WeightsHeatMap
import numpy as np

class PerNetWeightsHeatMap(WeightsHeatMap, PerNet):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, bandwidth=0.5):
        super().__init__(n_layers, cut_first_n_chunks, bandwidth)
        self.weights = None
        self.reduced_weights = None

        self.fig, self.ax = plt.subplots(nrows=1, ncols=1, figsize=(10, 10))

    def add_weights(self, weights):
        if self.weights is None:
            self.weights = np.array(weights)
        else:
            self.weights = np.vstack((self.weights, weights))

    def _create_chart(self):
        self._pca()
        density, x_max, x_min, y_max, y_min = self._kde()

        self.ax.set_title("Density")
        self.ax.imshow(density.T, origin='lower', extent=[x_min, x_max, y_min, y_max], cmap='hot')

    def _pca(self):
        pca = PCA(n_components=2)
        self.reduced_weights = pca.fit_transform(self.weights[self.cut_first_n_chunks:])

    def _kde(self):
        x_min, x_max = self.reduced_weights[:, 0].min() - 1, self.reduced_weights[:, 0].max() + 1
        y_min, y_max = self.reduced_weights[:, 1].min() - 1, self.reduced_weights[:, 1].max() + 1

        xx, yy = np.meshgrid(
            np.linspace(x_min, x_max, 100),
            np.linspace(y_min, y_max, 100)
        )

        grid = np.c_[xx.ravel(), yy.ravel()]

        kde = KernelDensity(bandwidth=self.bandwidth, kernel='gaussian')
        kde.fit(self.reduced_weights)
        log_density= kde.score_samples(grid)
        return np.exp(log_density).reshape(xx.shape), x_max, x_min, y_max, y_min

    def plot(self):
        self._create_chart()

    def save(self, filename="PerNetWeightsHeatmap.png", path="images/heatmaps"):
        self.fig.savefig(fname=f"../../{path}/{filename}")