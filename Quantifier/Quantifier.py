import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import KernelDensity

class Quantifier:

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
        pass