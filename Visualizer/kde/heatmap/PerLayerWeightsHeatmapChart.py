import numpy as np
from matplotlib import pyplot as plt
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KernelDensity

from Monitor.PerLayer import PerLayer
from Visualizer.kde.heatmap.WeightsHeatmapChart import WeightsHeatMapChart

from save_config import SAVING_DIR

class PerLayerWeightsHeatMapChart(WeightsHeatMapChart, PerLayer):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, kernel_bandwidth='auto', save_chart=False, filename="heatmap_per_layer"):
        super().__init__(n_layers, cut_first_n_chunks, kernel_bandwidth)
        self.weights = None
        self.weights_inited = False
        self.save_chart = save_chart
        self.filename = filename
        self.used_kernel_bandwidth = None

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

        for n_of_layer in range(self.n_layers):
            self.weights[n_of_layer] = weights[n_of_layer]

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

        if self.kernel_bandwidth == 'auto':
            bandwidths = np.logspace(-2, 1, 30)

            grid_cv = GridSearchCV(
                KernelDensity(kernel="gaussian"),
                {"bandwidth": bandwidths},
                cv=5
            )

            grid_cv.fit(X=reduced_weights)

            best_kde = grid_cv.best_estimator_

            if self.used_kernel_bandwidth is None:
                self.used_kernel_bandwidth = []

            self.used_kernel_bandwidth.append(grid_cv.best_params_)

        else:
            best_kde = KernelDensity(bandwidth=self.kernel_bandwidth, kernel='gaussian')
            self.used_kernel_bandwidth = self.kernel_bandwidth

            if self.used_kernel_bandwidth is None:
                self.used_kernel_bandwidth = self.kernel_bandwidth

            self.used_kernel_bandwidth = self.kernel_bandwidth

        best_kde.fit(reduced_weights)
        log_density = best_kde.score_samples(grid)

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

        if self.save_chart:
            self.save()

    def save(self):
        self.fig.savefig(fname=f"{SAVING_DIR}/{self.filename}.{self.format}")