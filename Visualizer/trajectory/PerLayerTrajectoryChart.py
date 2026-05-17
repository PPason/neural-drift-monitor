import numpy as np
from matplotlib import pyplot as plt

from Monitor.PerLayer import PerLayer
from Visualizer.trajectory.TrajectoryChart import TrajectoryChart

class PerLayerTrajectoryChart(TrajectoryChart, PerLayer):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, method='pca'):
        super().__init__(n_layers, cut_first_n_chunks, method)
        self.weights = None
        self.weights_inited = False

        self.fig, self.ax = None, None

    def _dimensionality_reduction(self, weights):
        return self.dimensionality_reductor.fit_transform(weights[self.cut_first_n_chunks:])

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

        for (i, weight) in enumerate(weights):
            if self.weights[i] is None:
                self.weights[i] = np.ravel(weight)
            else:
                self.weights[i] = np.vstack((self.weights[i], np.ravel(weight)))

    def _create_chart(self):
        self.fig, self.ax = plt.subplots(nrows=1, ncols=self.n_layers, figsize=(10, 10))

        for n_layer in range(self.n_layers):
            reduced_weights = self._dimensionality_reduction(self.weights[n_layer])

            self.ax[n_layer].set_title(f"Layer {n_layer}, Weights Trajectory")
            self.ax[n_layer].plot(reduced_weights[:, 0], reduced_weights[:, 1])

    def plot(self):
        self._create_chart()

    def save(self, filename="PerLayerTrajectoryChart.png", path="images/trajectories"):
        self.fig.savefig(fname=f"../../{path}/{filename}")