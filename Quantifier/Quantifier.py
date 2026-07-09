import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import KernelDensity
from Quantifier.QuantifierHistory import QuantifierHistory

class Quantifier:

    def __init__(self):
        self.history = QuantifierHistory()

    def distance_net(self, n_chunks, window_size):
        distances = []

        for n_chunk in n_chunks:
            data1 = self.history.history_pca_net[n_chunk-window_size:n_chunk, :]
            data2 = self.history.history_pca_net[n_chunk:n_chunk+window_size, :]

            distances.append(self.hellinger_distance_kde(data1, data2))

        return distances

    def distance_layers(self, n_chunks, window_size):
        distances = []

        for layer in self.history.history_pca_layers:
            dist = []

            for n_chunk in n_chunks:
                data1 = layer[n_chunk - window_size:n_chunk, :]
                data2 = layer[n_chunk:n_chunk + window_size, :]

                dist.append(self.hellinger_distance_kde(data1, data2))

            distances.append(dist)

        return distances

    def pca(self, data):
        pca = PCA(n_components=2)

        return pca.fit_transform(data), pca.explained_variance_ratio_

    def kde(self, data, kernel_bandwidth='auto', min_max=None):
        if min_max is None:
            x_min, x_max = data[:, 0].min() - 1, data[:, 0].max() + 1
            y_min, y_max = data[:, 1].min() - 1, data[:, 1].max() + 1

            xx, yy = np.meshgrid(
                np.linspace(x_min, x_max, 100),
                np.linspace(y_min, y_max, 100)
            )

            grid = np.c_[xx.ravel(), yy.ravel()]

        else:
            x_min, x_max = min_max[0], min_max[1]
            y_min, y_max = min_max[2], min_max[3]

            xx, yy = np.meshgrid(
                np.linspace(x_min, x_max, 100),
                np.linspace(y_min, y_max, 100)
            )

            grid = np.c_[xx.ravel(), yy.ravel()]

        if kernel_bandwidth == 'auto':
            kernel_bandwidth = np.std(data) * data.shape[0] ** (-1 / 6)

        kde = KernelDensity(kernel='gaussian', bandwidth=kernel_bandwidth)

        kde.fit(data)
        log_density = kde.score_samples(grid)

        return np.exp(log_density).reshape(xx.shape), kernel_bandwidth, [x_min, x_max, y_max, y_min]

    def hellinger_distance_kde(self, data1, data2):
        all_data = np.vstack([data1, data2])

        x_min, x_max = all_data[:, 0].min() - 1, all_data[:, 0].max() + 1
        y_min, y_max = all_data[:, 1].min() - 1, all_data[:, 1].max() + 1

        xx, yy = np.meshgrid(
            np.linspace(x_min, x_max, 100),
            np.linspace(y_min, y_max, 100)
        )

        grid = np.c_[xx.ravel(), yy.ravel()]

        kernel_bandwidth = np.std(all_data) * all_data.shape[0] ** (-1 / 6)

        kde1 = KernelDensity(kernel='gaussian', bandwidth=kernel_bandwidth)
        kde2 = KernelDensity(kernel='gaussian', bandwidth=kernel_bandwidth)

        kde1.fit(data1)
        kde2.fit(data2)

        log_density1 = kde1.score_samples(grid)
        log_density2 = kde2.score_samples(grid)

        density1 = np.exp(log_density1)
        density2 = np.exp(log_density2)

        dx = xx[0, 1] - xx[0, 0]
        dy = yy[1, 0] - yy[0, 0]

        return np.sqrt(0.5 * np.sum((np.sqrt(density1) - np.sqrt(density2))**2) * dx * dy)