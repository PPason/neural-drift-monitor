import numpy as np
from matplotlib import pyplot as plt

from Visualizer.Chart import Chart

class LossChart(Chart):

    def __init__(self, errors, cut_first_n_chunks=0):
        super().__init__(cut_first_n_chunks)
        self.errors = errors

        self.fig, self.ax = plt.subplots(nrows=1, ncols=1, figsize=(10, 10))

    def plot(self):
        self.ax.set(xlabel='N Chunk', ylabel='Loss')
        self.ax.set_title('Loss')
        self.ax.plot(np.arange(self.cut_first_n_chunks, len(self.errors)), self.errors[self.cut_first_n_chunks:])

    def save(self, filename="Loss.png", path="images/loss"):
        self.fig.savefig(fname=f"../../{path}/{filename}")