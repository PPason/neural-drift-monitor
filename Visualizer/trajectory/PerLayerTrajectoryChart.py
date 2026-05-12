import numpy as np
from matplotlib import pyplot as plt
from sklearn.decomposition import PCA

from Visualizer.trajectory.TrajectoryChart import TrajectoryChart

class PerLayerTrajectoryChart(TrajectoryChart):

    def __init__(self, n_layers=None, cut_first_n_chunks=0):
        super().__init__(n_layers, cut_first_n_chunks)
        self.weights = None
        self.weights_inited = False

        self.fig, self.ax = plt.subplots(nrows=1, ncols=self.n_layers, figsize=(10, 10))

    def _dimensionality_reduction(self, weights):
            pca = PCA(n_components=2)
            return pca.fit_transform(weights)

    def debug_show_weights(self):
        print(f"len : {len(self.weights)}")

        for i in range(self.n_layers):
            print(f"layer: {i}, shape: {self.weights[i].shape}")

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
            weight = np.asarray(weight)

            if self.weights[i] is None:
                self.weights[i] = weight.reshape(1, -1)
            else:
                self.weights[i] = np.vstack((self.weights[i], weight.reshape(1, -1)))

    def _create_chart(self):
        for n_layer in range(self.n_layers):
            reduced_weights = self._dimensionality_reduction(self.weights[n_layer])
            #print(reduced_weights.shape)
            self.ax[n_layer].set_title(f"Layer {n_layer}, Weights Trajectory")
            self.ax[n_layer].plot(reduced_weights[:, 0], reduced_weights[:, 1])

    def plot(self):
        self._create_chart()