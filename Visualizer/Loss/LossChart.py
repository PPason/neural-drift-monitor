import numpy as np
from matplotlib import pyplot as plt

from Visualizer.Chart import Chart
from Visualizer.utils.filters.EmptyFilter import EmptyFilter
from Visualizer.utils.filters.GaussianFilter import GaussianFilter
from Visualizer.utils.filters.MedianFilter import MedianFilter

class LossChart(Chart):

    def __init__(self, errors, cut_first_n_chunks=0, chart_filter=None, filter_attribute=None, save_chart=False, filename="loss"):
        super().__init__(cut_first_n_chunks)
        self.errors = errors
        self.chart_filter = chart_filter
        self.filter_attribute = filter_attribute
        self.path = "saved/charts/loss"
        self.filename = filename
        self.save_chart = save_chart

        self.fig, self.ax = plt.subplots(nrows=1, ncols=1, figsize=(10, 10))

    def _init_filter(self):
        match self.chart_filter:
            case "gaussian":
                self.chart_filter = GaussianFilter(self.filter_attribute)
            case "median":
                self.chart_filter = MedianFilter(self.filter_attribute)
            case _:
                self.chart_filter = EmptyFilter(self.filter_attribute)

    def plot(self):
        self._init_filter()

        self.ax.set(xlabel='N Chunk', ylabel='Loss')
        self.ax.set_title('Loss')

        filtered = self.chart_filter.filter(self.errors[self.cut_first_n_chunks:])

        self.ax.plot(np.arange(self.cut_first_n_chunks, len(self.errors)), filtered)

        if self.save_chart:
            self.save()

    def save(self):
        self.fig.savefig(fname=f"../../{self.path}/{self.filename}{self.format}")