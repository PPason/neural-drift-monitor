from matplotlib import pyplot as plt
from sklearn.decomposition import PCA
from sklearn.neighbors import KernelDensity
from matplotlib.animation import FuncAnimation

from Monitor.PerNet import PerNet
import numpy as np

from Visualizer.kde.heatmap.WeightsHeatMapAnimation import WeightsHeatMapAnimation

class PerNetWeightsHeatMapAnimation(WeightsHeatMapAnimation, PerNet):

    def __init__(self, n_layers=None, windows_size=100, cut_first_n_chunks=0, bandwidth=0.5):
        super().__init__(n_layers, windows_size, cut_first_n_chunks, bandwidth)
        self.animation = None
        self.weights = None
        self.reduced_weights = None

        self.fig, self.ax = plt.subplots(nrows=1, ncols=1, figsize=(10, 10))
        self.ax.set_title("Density")

    def add_weights(self, weights):
        self.weights = weights["weights_history"]
        self._pca()

    def _find_min_and_max(self):
        self.x_min, self.x_max = self.reduced_weights[:, 0].min() - 1, self.reduced_weights[:, 0].max() + 1
        self.y_min, self.y_max = self.reduced_weights[:, 1].min() - 1, self.reduced_weights[:, 1].max() + 1

    def _pca(self):
        pca = PCA(n_components=2)
        self.reduced_weights = pca.fit_transform(self.weights[self.cut_first_n_chunks:])

    def _kde(self, frame):
        xx, yy = np.meshgrid(
            np.linspace(self.x_min, self.x_max, 100),
            np.linspace(self.y_min, self.y_max, 100)
        )

        grid = np.c_[xx.ravel(), yy.ravel()]

        kde = KernelDensity(bandwidth=self.bandwidth, kernel='gaussian')
        kde.fit(self.reduced_weights[frame*self.windows_size:(frame+1)*self.windows_size, :])
        log_density= kde.score_samples(grid)

        return np.exp(log_density).reshape(xx.shape)

    def _update(self, frame):
        density = self._kde(frame)

        self.ax.imshow(density.T, origin='lower', extent=[self.x_min, self.x_max, self.y_min, self.y_max], cmap='hot')

    def plot(self):
        self._find_min_and_max()
        self.animation = FuncAnimation(self.fig, self._update, frames=int(len(self.reduced_weights)/self.windows_size), interval=100, blit=False)

    def save(self, filename="PerNetWeightsHeatmap.png", path="images/heatmaps"):
        self.fig.savefig(fname=f"../../{path}/{filename}")