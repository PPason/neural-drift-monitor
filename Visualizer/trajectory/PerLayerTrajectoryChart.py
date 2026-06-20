import numpy as np
from matplotlib import pyplot as plt
from sklearn.decomposition import PCA

from Monitor.PerLayer import PerLayer
from Visualizer.trajectory.TrajectoryChart import TrajectoryChart

class PerLayerTrajectoryChart(TrajectoryChart, PerLayer):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, save_chart=False, filename="trajectory_per_layer"):
        super().__init__(n_layers, cut_first_n_chunks)
        self.weights = None
        self.weights_inited = False
        self.filename = filename
        self.save_chart = save_chart

        self.fig, self.ax = None, None

    def _dimensionality_reduction(self, weights):
        pca = PCA(n_components=2)

        return pca.fit_transform(weights[self.cut_first_n_chunks:]), pca.explained_variance_ratio_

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

        for n_of_layer, m in weights.items():
            for i, (weight, values) in enumerate(m.items()):
                self.weights[n_of_layer] = values

    def _create_chart(self):
        self.fig, self.ax = plt.subplots(nrows=1, ncols=self.n_layers, figsize=(10, 10))

        for n_layer in range(self.n_layers):
            reduced_weights, explained_variance_ratio = self._dimensionality_reduction(self.weights[n_layer])

            self.ax[n_layer].set_title(f"Layer {n_layer}, Weights Trajectory")
            self.ax[n_layer].set_xlabel(f"1st PCA component: {explained_variance_ratio[0] * 100:.3f}")
            self.ax[n_layer].set_ylabel(f"2nd PCA component: {explained_variance_ratio[1] * 100:.3f}")

            # red is first
            self.ax[n_layer].scatter(reduced_weights[0, 0], reduced_weights[0, 1], c='red', zorder=10)

            self.ax[n_layer].scatter(reduced_weights[1:, 0], reduced_weights[1:, 1])

    def plot(self):
        self._create_chart()

        if self.save_chart:
            self.save()

    def save(self):
        self.fig.savefig(fname=f"../../{self.path}/{self.filename}{self.format}")