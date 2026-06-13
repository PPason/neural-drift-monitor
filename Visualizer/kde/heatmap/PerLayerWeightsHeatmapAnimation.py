from matplotlib import pyplot as plt
from sklearn.decomposition import PCA
from sklearn.neighbors import KernelDensity
from matplotlib.animation import FuncAnimation

from Monitor.PerLayer import PerLayer
import numpy as np

from Visualizer.kde.heatmap.WeightsHeatMapAnimation import WeightsHeatMapAnimation

class PerLayerWeightsHeatMapAnimation(WeightsHeatMapAnimation, PerLayer):

    def __init__(self, n_layers=None, window_size=100, cut_first_n_chunks=0, bandwidth=0.5, save_animation=False, filename="heatmap_animation.gif"):
        super().__init__(n_layers, window_size, cut_first_n_chunks, bandwidth)
        self.animation = None
        self.weights = None
        self.reduced_weights = None
        self.save_animation = save_animation
        self.filename = filename
        self.kde_history = None
        self.min_and_max_x_y = None

        self.fig, self.ax = None, None

    def _find_amount_of_layers(self, weights):
        self.n_layers = len(weights)

        self.weights = [None] * self.n_layers
        self.reduced_weights = [None] * self.n_layers
        self.min_and_max_x_y = [None] * self.n_layers
        self.kde_history =  [ [] for _ in range(self.n_layers) ]

    def add_weights(self, weights):
        self._find_amount_of_layers(weights)

        for n_of_layer, m in weights.items():
            for i, (weight, values) in enumerate(m.items()):
                self.weights[n_of_layer] = values
                self.reduced_weights[n_of_layer] = self._pca(self.weights[n_of_layer])
                self.min_and_max_x_y[n_of_layer] = self._find_min_and_max(self.reduced_weights[n_of_layer])
                self._kde(n_of_layer)

    def _find_min_and_max(self, reduced_weights):
        x_min, x_max = reduced_weights[:, 0].min() - 1, reduced_weights[:, 0].max() + 1
        y_min, y_max = reduced_weights[:, 1].min() - 1, reduced_weights[:, 1].max() + 1

        return [x_min, x_max, y_min, y_max]

    def _pca(self, weights):
        pca = PCA(n_components=2)

        return pca.fit_transform(weights[self.cut_first_n_chunks:])

    def _kde(self, n_of_layer):
        xx, yy = np.meshgrid(
            np.linspace(self.min_and_max_x_y[n_of_layer][0], self.min_and_max_x_y[n_of_layer][1], 100),
            np.linspace(self.min_and_max_x_y[n_of_layer][2], self.min_and_max_x_y[n_of_layer][3], 100)
        )

        grid = np.c_[xx.ravel(), yy.ravel()]

        for i in range(int(len(self.reduced_weights[n_of_layer])/self.window_size)):
            kde = KernelDensity(bandwidth=self.bandwidth, kernel='gaussian')
            kde.fit(self.reduced_weights[n_of_layer][i*self.window_size:(i+1)*self.window_size, :])
            log_density = kde.score_samples(grid)

            density = np.exp(log_density).reshape(xx.shape)

            self.kde_history[n_of_layer].append(density)

    def _update(self, frame):
        for i in range(self.n_layers):
            self.ax[i].imshow(self.kde_history[i][frame].T, origin='lower', cmap='hot')
            self.ax[i].set_title(f"Density | chunks {frame*self.window_size} - {(frame+1)*self.window_size}")

    def plot(self):
        self.fig, self.ax = plt.subplots(nrows=1, ncols=self.n_layers, figsize=(10, 10))

        self.animation = FuncAnimation(self.fig, self._update, frames=int(len(self.reduced_weights[0])/self.window_size), interval=100, blit=False)

        if self.save_animation:
            self.save()

    def save(self):
        self.animation.save(f"../../{self.path}/{self.filename}", writer='pillow', fps=30)