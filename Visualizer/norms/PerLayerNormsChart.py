import numpy as np
from matplotlib import pyplot as plt

from Monitor.PerLayer import PerLayer
from Visualizer.norms.NormsChart import NormsChart

class PerLayerNormsChart(NormsChart, PerLayer):

    def __init__(self, n_layers=None, cut_first_n_chunks=0):
        super().__init__(n_layers, cut_first_n_chunks)
        self.weights_norms = None
        self.weights_norms_inited = False

        self.fig, self.ax = None, None

    def _find_amount_of_layers(self, weights):
        self.n_layers = len(weights)

    def _calculate_weights_norms(self, weights):
        # actually weight is matrix (or vector)
        for (i, weight) in enumerate(weights):
            self.weights_norms[i].append(np.linalg.norm(weight))

    def _init_weights_norms(self):
        self.weights_norms_inited = True

        self.weights_norms = []

        for i in range(self.n_layers):
            self.weights_norms.append([])

    def add_weights(self, weights):
        if self.n_layers is None:
            self._find_amount_of_layers(weights)

        if not self.weights_norms_inited:
            self._init_weights_norms()

        self._calculate_weights_norms(weights)

    def _create_chart(self):
        self.fig, self.ax = plt.subplots(nrows=1, ncols=self.n_layers, figsize=(10, 10))

        for n_layer in range(self.n_layers):
            self.ax[n_layer].set_title(f"Layer {n_layer}, Weights L2 norm per n chunk")
            self.ax[n_layer].plot(np.arange(self.cut_first_n_chunks, len(self.weights_norms[n_layer])), self.weights_norms[n_layer][self.cut_first_n_chunks:])

    def plot(self):
        self._create_chart()

    def save(self, filename="PerLayerNormsChart.png", path="images/norms"):
        self.fig.savefig(fname=f"../../{path}/{filename}")