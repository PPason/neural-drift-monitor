import numpy as np
from matplotlib import pyplot as plt

from Visualizer.Chart import Chart
from Visualizer.utils.filters.EmptyFilter import EmptyFilter
from Visualizer.utils.filters.GaussianFilter import GaussianFilter
from Visualizer.utils.filters.MedianFilter import MedianFilter

class LossChart(Chart):

    def __init__(self, errors, cut_first_n_chunks=0, chart_filter=None):
        super().__init__(cut_first_n_chunks)
        self.errors = errors
        self.chart_filter = chart_filter

        self.fig, self.ax = plt.subplots(nrows=1, ncols=1, figsize=(10, 10))

    def _init_filter(self):
        match self.chart_filter:
            case "gaussian":
                self.chart_filter = GaussianFilter()
            case "median":
                self.chart_filter = MedianFilter()
            case _:
                self.chart_filter = EmptyFilter()

    def plot(self):
        self._init_filter()

        self.ax.set(xlabel='N Chunk', ylabel='Loss')
        self.ax.set_title('Loss')

        filtered = self.chart_filter.filter(self.errors[self.cut_first_n_chunks:])

        self.ax.plot(np.arange(self.cut_first_n_chunks, len(self.errors)), filtered)

    def save(self, filename="Loss.png", path="images/loss"):
        self.fig.savefig(fname=f"../../{path}/{filename}")