import numpy as np
from matplotlib import pyplot as plt

from Monitor.PerNet import PerNet
from Visualizer.norms.NormsChart import NormsChart

from save_config import SAVING_DIR

class PerNetNormsChart(NormsChart, PerNet):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, save_chart=False, filename="norms_per_net"):
        super().__init__(n_layers, cut_first_n_chunks)
        self.weights_norms = []
        self.filename = filename
        self.save_chart = save_chart

    def add_weights(self, weights):
        self._calculate_weights_norms(weights)

    def _calculate_weights_norms(self, weights):
        # actually weights has to be flattened vector
        self.weights_norms.append(np.linalg.norm(weights))

    def _create_chart(self):
        self.fig, self.ax = plt.subplots(nrows=1, ncols=1, figsize=(10, 10))

        self.ax.set_title(f"Weights L2 norm per n chunk")
        self.ax.plot(np.arange(self.cut_first_n_chunks, len(self.weights_norms)), self.weights_norms[self.cut_first_n_chunks:])

    def plot(self):
        self._create_chart()

        if self.save_chart:
            self.save()

    def save(self):
        self.fig.savefig(fname=f"{SAVING_DIR}/{self.filename}.{self.format}")