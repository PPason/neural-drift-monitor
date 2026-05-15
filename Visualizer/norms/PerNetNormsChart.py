import numpy as np
from matplotlib import pyplot as plt

from Visualizer.norms.NormsChart import NormsChart

class PerNetNormsChart(NormsChart):

    def __init__(self, n_layers=None, cut_first_n_chunks=0):
        super().__init__(n_layers, cut_first_n_chunks)
        self.weights_norms = []

        self.fig, self.ax = plt.subplots(nrows=1, ncols=1, figsize=(10, 10))

    def _flatten(self, weights):
        return np.concatenate([x.ravel() for x in weights])

    def add_weights(self, weights):
        self._calculate_weights_norms(self._flatten(weights))

    def _calculate_weights_norms(self, weights):
        # actually weights has to be flattened vector
        self.weights_norms.append(np.linalg.norm(weights))

    def _create_chart(self):
        self.ax.set_title(f"Weights L2 norm per n chunk")
        self.ax.plot(np.arange(self.cut_first_n_chunks, len(self.weights_norms)), self.weights_norms[self.cut_first_n_chunks:])

    def plot(self):
        self._create_chart()

    def save(self, filename="PerNetNormsChart.png", path="images/norms"):
        self.fig.savefig(fname=f"../../{path}/{filename}")