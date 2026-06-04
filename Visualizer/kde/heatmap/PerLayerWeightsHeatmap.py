import numpy as np
from matplotlib import pyplot as plt
from sklearn.decomposition import PCA
from sklearn.neighbors import KernelDensity

from Monitor.PerLayer import PerLayer
from Visualizer.kde.heatmap.WeightsHeatmap import WeightsHeatMap

class PerLayerWeightsHeatMap(WeightsHeatMap, PerLayer):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, bandwidth=0.5):
        super().__init__(n_layers, cut_first_n_chunks, bandwidth)
        self.weights = None
        self.weights_inited = False

        self.fig, self.ax = None, None

    def _init_weights(self):
        self.weights_inited = True

        self.weights = [None] * self.n_layers

    def _find_amount_of_layers(self, weights):
        self.n_layers = len(weights)

    def add_weights(self, weights):
        if self.n_layers is None:
            self._find_amount_of_layers(weights)

        if not self.weights_inited:
            self._init_weights()

        for (i, weight) in enumerate(weights):
            if self.weights[i] is None:
                self.weights[i] = np.ravel(weight)
            else:
                self.weights[i] = np.vstack((self.weights[i], np.ravel(weight)))

    def _pca(self, weights):
        pca = PCA(n_components=2)
        return pca.fit_transform(weights[self.cut_first_n_chunks:])

    def _kde(self, reduced_weights):
        x_min, x_max = reduced_weights[:, 0].min() - 1, reduced_weights[:, 0].max() + 1
        y_min, y_max = reduced_weights[:, 1].min() - 1, reduced_weights[:, 1].max() + 1

        xx, yy = np.meshgrid(
            np.linspace(x_min, x_max, 100),
            np.linspace(y_min, y_max, 100)
        )

        grid = np.c_[xx.ravel(), yy.ravel()]

        kde = KernelDensity(bandwidth=self.bandwidth, kernel='gaussian')
        kde.fit(reduced_weights)
        log_density = kde.score_samples(grid)

        return np.exp(log_density).reshape(xx.shape), x_min, x_max, y_min, y_max

    def _create_chart(self):
        self.fig, self.ax = plt.subplots(nrows=1, ncols=self.n_layers, figsize=(10, 10))

        for n_layer in range(self.n_layers):
            reduced_weights = self._pca(self.weights[n_layer])

            density, x_min, x_max, y_min, y_max = self._kde(reduced_weights)

            self.ax[n_layer].set_title(f"Layer {n_layer}, Density")
            self.ax[n_layer].imshow(density.T, origin='lower', extent=[x_min, x_max, y_min, y_max], cmap='hot')

    def plot(self):
        self._create_chart()

    def save(self, filename="PerLayerWeightsHeatmap.png", path="images/heatmaps"):
        self.fig.savefig(fname=f"../../{path}/{filename}")