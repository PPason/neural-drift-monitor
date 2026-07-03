from matplotlib import pyplot as plt
from sklearn.decomposition import PCA
from sklearn.neighbors import KernelDensity
from matplotlib.animation import FuncAnimation

from Monitor.PerNet import PerNet
import numpy as np

from Visualizer.kde.heatmap.WeightsHeatMapAnimation import WeightsHeatMapAnimation

from save_config import SAVING_DIR

class PerNetWeightsHeatMapAnimation(WeightsHeatMapAnimation, PerNet):

    def __init__(self, n_layers=None, window_size=100, cut_first_n_chunks=0, kernel_bandwidth='auto', save_animation=False, filename="heatmap_animation"):
        super().__init__(n_layers, window_size, cut_first_n_chunks, kernel_bandwidth)
        self.animation = None
        self.weights = None
        self.reduced_weights = None
        self.save_animation = save_animation
        self.filename = filename
        self.kde_history = []

    def add_weights(self, weights):
        self.weights = weights
        self._pca()

    def _find_min_and_max(self):
        self.x_min, self.x_max = self.reduced_weights[:, 0].min() - 1, self.reduced_weights[:, 0].max() + 1
        self.y_min, self.y_max = self.reduced_weights[:, 1].min() - 1, self.reduced_weights[:, 1].max() + 1

    def _pca(self):
        pca = PCA(n_components=2)
        self.reduced_weights = pca.fit_transform(self.weights[self.cut_first_n_chunks:])

    def _kde(self):
        xx, yy = np.meshgrid(
            np.linspace(self.x_min, self.x_max, 100),
            np.linspace(self.y_min, self.y_max, 100)
        )

        grid = np.c_[xx.ravel(), yy.ravel()]

        if self.kernel_bandwidth == 'auto':
            self.kernel_bandwidth = np.std(self.reduced_weights) * self.reduced_weights.shape[0] ** (-1 / 6)

        for i in range(int(len(self.reduced_weights)/self.window_size)):
            kde = KernelDensity(bandwidth=self.kernel_bandwidth, kernel='gaussian')
            kde.fit(self.reduced_weights[i*self.window_size:(i+1)*self.window_size, :])
            log_density = kde.score_samples(grid)

            density = np.exp(log_density).reshape(xx.shape)

            self.kde_history.append(density)

    def _update(self, frame):
        self.ax.imshow(self.kde_history[frame].T, origin='lower', cmap='hot')
        self.ax.set_title(f"Density | chunks {frame*self.window_size} - {(frame+1)*self.window_size}")

    def plot(self):
        self._find_min_and_max()
        self._kde()

        self.fig, self.ax = plt.subplots(nrows=1, ncols=1, figsize=(10, 10))
        self.ax.set_title("Density")

        self.animation = FuncAnimation(self.fig, self._update, frames=int(len(self.reduced_weights)/self.window_size), interval=1000, blit=False)

        if self.save_animation:
            self.save()

    def save(self):
        self.animation.save(f"{SAVING_DIR}/{self.filename}.{self.format}", writer='pillow', fps=2)