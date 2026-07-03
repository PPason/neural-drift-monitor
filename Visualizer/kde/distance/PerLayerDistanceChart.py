import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import KernelDensity

from Monitor.PerLayer import PerLayer
from Visualizer.kde.distance.DistanceChart import DistanceChart
from save_config import SAVING_DIR
from matplotlib import pyplot as plt

class PerLayerDistanceChart(DistanceChart, PerLayer):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, window_size=100, kernel_bandwidth='auto', save_chart=False, filename="heatmap_per_layer"):
        super().__init__(n_layers=n_layers, cut_first_n_chunks=cut_first_n_chunks, kernel_bandwidth=kernel_bandwidth, window_size=window_size)
        self.weights = None
        self.reduced_weights = None
        self.save_chart = save_chart
        self.filename = filename
        self.weights_inited = False
        self.used_kernel_bandwidth = None

    def _init_weights(self):
        self.weights_inited = True

        self.weights = [None] * self.n_layers

    def _find_amount_of_layers(self, weights):
        self.n_layers = len(weights)
        self.used_kernel_bandwidth = [None] * self.n_layers

    def add_weights(self, weights):
        if self.n_layers is None:
            self._find_amount_of_layers(weights)

        if not self.weights_inited:
            self._init_weights()

        for n_of_layer in range(self.n_layers):
            self.weights[n_of_layer] = weights[n_of_layer]

    def _pca(self, weights):
        pca = PCA(n_components=2)
        return pca.fit_transform(weights)

    def _kde_helinger(self, data1, data2, n_layer):
        all_data = np.vstack([data1, data2])

        min_x, min_y = all_data.min(axis=0) - 1
        max_x, max_y = all_data.max(axis=0) + 1

        xx, yy = np.meshgrid(
            np.linspace(min_x, max_x, 50),
            np.linspace(min_y, max_y, 50)
        )

        grid = np.c_[xx.ravel(), yy.ravel()]

        if self.used_kernel_bandwidth[n_layer] is None:
            self.used_kernel_bandwidth[n_layer] = np.std(data1) * data1.shape[0] ** (-1 / 6)

        kde1 = KernelDensity(bandwidth=self.used_kernel_bandwidth[n_layer]).fit(data1)
        kde2 = KernelDensity(bandwidth=self.used_kernel_bandwidth[n_layer]).fit(data2)

        pdf1 = np.exp(kde1.score_samples(grid)).reshape(xx.shape)
        pdf2 = np.exp(kde2.score_samples(grid)).reshape(xx.shape)

        dx = xx[0, 1] - xx[0, 0]
        dy = yy[1, 0] - yy[0, 0]

        dist = np.sqrt(0.5 * np.sum((np.sqrt(pdf1) - np.sqrt(pdf2)) ** 2) * (dx * dy))

        return dist

    def _create_chart(self):
        self.fig, self.ax = plt.subplots(nrows=1, ncols=self.n_layers, figsize=(10, 10))

        for n_layer in range(self.n_layers):

            reduced_weights = self._pca(self.weights[n_layer])

            distances = []

            for t in range(self.window_size, len(reduced_weights) - self.window_size):
                distances.append(self._kde_helinger(reduced_weights[t - self.window_size:t, :], reduced_weights[t:t + self.window_size, :], n_layer))

            self.ax[n_layer].plot(distances)
            self.ax[n_layer].set_xlabel('Chunk')
            self.ax[n_layer].set_ylabel('Hellinger Distance')
            self.ax[n_layer].set_title(f'Layer: {n_layer} Hellinger Distance')

    def plot(self):
        self._create_chart()

        if self.save_chart:
            self.save()

    def save(self):
        self.fig.savefig(fname=f"{SAVING_DIR}/{self.filename}.{self.format}")