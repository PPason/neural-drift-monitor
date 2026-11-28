import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import KernelDensity
from Quantifier.QuantifierHistory import QuantifierHistory

class Quantifier:

    def __init__(self):
        self.history = QuantifierHistory()

    def distance_net(self, n_chunks, window_size, kernel_bandwidth):
        distances = []

        max_index = len(self.history.history_pca_net)

        for n_chunk in n_chunks:
            start = max(0, n_chunk - window_size)
            end = min(max_index, n_chunk + window_size)

            data1 = self.history.history_pca_net[start:n_chunk, :]
            data2 = self.history.history_pca_net[n_chunk:end, :]

            distances.append(self.hellinger_distance_kde(data1, data2, kernel_bandwidth))

        return distances

    def distance_layers(self, n_chunks, window_size, kernel_bandwidths):
        distances = []

        for i, layer in enumerate(self.history.history_pca_layer):
            dist = []

            max_index = len(layer)

            for n_chunk in n_chunks:
                start = max(0, n_chunk - window_size)
                end = min(max_index, n_chunk + window_size)

                data1 = layer[start:n_chunk, :]
                data2 = layer[n_chunk:end, :]

                dist.append(self.hellinger_distance_kde(data1, data2, kernel_bandwidths[i]))

            distances.append(dist)

        return distances

    def pca(self, data, return_eigen_vectors=False):
        pca = PCA(n_components=2)

        if return_eigen_vectors:
            return pca.fit(data), pca.explained_variance_ratio_, pca.components_

        return pca.fit_transform(data), pca.explained_variance_ratio_

    def kde(self, data, kernel_bandwidth='silverman', min_max=None):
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

        kde = KernelDensity(kernel='gaussian', bandwidth=kernel_bandwidth)

        kde.fit(data)
        log_density = kde.score_samples(grid)

        return np.exp(log_density).reshape(xx.shape), kde.bandwidth_, [x_min, x_max, y_max, y_min]

    def hellinger_distance_kde(self, data1, data2, kernel_bandwidth='silverman'):
        if len(data1) == 0 or len(data2) == 0:
            return np.nan

        all_data = np.vstack([data1, data2])

        kde = KernelDensity(kernel='gaussian', bandwidth=kernel_bandwidth)
        kde.fit(all_data)

        bandwidth = kde.bandwidth_

        kde1 = KernelDensity(kernel='gaussian', bandwidth=bandwidth)
        kde2 = KernelDensity(kernel='gaussian', bandwidth=bandwidth)

        kde1.fit(data1)
        kde2.fit(data2)

        x_min, x_max = all_data[:, 0].min() - 3 * bandwidth, all_data[:, 0].max() + 3 * bandwidth
        y_min, y_max = all_data[:, 1].min() - 3 * bandwidth, all_data[:, 1].max() + 3 * bandwidth

        xx, yy = np.meshgrid(
            np.linspace(x_min, x_max, 200),
            np.linspace(y_min, y_max, 200)
        )

        grid = np.c_[xx.ravel(), yy.ravel()]

        density1 = np.exp(kde1.score_samples(grid)).reshape(xx.shape)
        density2 = np.exp(kde2.score_samples(grid)).reshape(xx.shape)

        dx = xx[0, 1] - xx[0, 0]
        dy = yy[1, 0] - yy[0, 0]

        return np.sqrt(0.5 * np.sum((np.sqrt(density1) - np.sqrt(density2))**2) * dx * dy)