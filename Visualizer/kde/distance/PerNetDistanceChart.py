import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import KernelDensity

from Monitor.PerNet import PerNet
from Visualizer.kde.distance.DistanceChart import DistanceChart
from save_config import SAVING_DIR
from matplotlib import pyplot as plt

class PerNetDistanceChart(DistanceChart, PerNet):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, window_size=100, kernel_bandwidth='auto', save_chart=False, filename="heatmap_per_net"):
        super().__init__(n_layers=n_layers, cut_first_n_chunks=cut_first_n_chunks, kernel_bandwidth=kernel_bandwidth, window_size=window_size)
        self.weights = None
        self.reduced_weights = None
        self.save_chart = save_chart
        self.filename = filename
        self.used_kernel_bandwidth = None

        if self.kernel_bandwidth != 'auto':
            self.used_kernel_bandwidth = self.kernel_bandwidth

    def add_weights(self, weights):
        self.weights = weights

    def _pca(self):
        pca = PCA(n_components=2)
        return pca.fit_transform(self.weights)

    def _kde_helinger(self, data1, data2):
        all_data = np.vstack([data1, data2])

        min_x, max_x = all_data[:, 0].min() - 1, all_data[:, 0].max() + 1
        min_y, max_y = all_data[:, 1].min() - 1, all_data[:, 1].max() + 1

        xx, yy = np.meshgrid(
            np.linspace(min_x, max_x, 50),
            np.linspace(min_y, max_y, 50)
        )

        grid = np.c_[xx.ravel(), yy.ravel()]

        if self.kernel_bandwidth == 'auto':
            self.kernel_bandwidth = np.std(data1) * data1.shape[0] ** (-1 / 6)
            self.used_kernel_bandwidth = self.kernel_bandwidth

        kde1 = KernelDensity(bandwidth=self.kernel_bandwidth).fit(data1)
        kde2 = KernelDensity(bandwidth=self.kernel_bandwidth).fit(data2)

        pdf1 = np.exp(kde1.score_samples(grid)).reshape(xx.shape)
        pdf2 = np.exp(kde2.score_samples(grid)).reshape(xx.shape)

        dx = xx[0, 1] - xx[0, 0]
        dy = yy[1, 0] - yy[0, 0]

        dist = np.sqrt(0.5 * np.sum((np.sqrt(pdf1) - np.sqrt(pdf2))**2) * (dx * dy))

        return dist

    def _create_chart(self):
        self.fig, self.ax = plt.subplots(nrows=1, ncols=1, figsize=(10, 10))

        reduced_weights = self._pca()

        distances = []

        for t in range(self.window_size, len(reduced_weights) - self.window_size):
            distances.append(self._kde_helinger(reduced_weights[t - self.window_size:t, :], reduced_weights[t:t + self.window_size, :]))

        self.ax.plot(distances)
        self.ax.set_xlabel('Chunk')
        self.ax.set_ylabel('Hellinger Distance')
        self.ax.set_title('Hellinger Distance')

    def plot(self):
        self._create_chart()

        if self.save_chart:
            self.save()

    def save(self):
        self.fig.savefig(fname=f"{SAVING_DIR}/{self.filename}.{self.format}")