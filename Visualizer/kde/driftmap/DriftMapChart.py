from abc import abstractmethod
from Visualizer.Chart import Chart

class DriftMapChart(Chart):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, kernel_bandwidth='silverman', windows_sizes=None, step_size=1, show=True):
        super().__init__(cut_first_n_chunks, show=show)
        self.n_layers = n_layers
        self.kernel_bandwidth = kernel_bandwidth
        self.step_size = step_size

        if windows_sizes is None:
            self.windows_sizes = [30]

        else:
            self.windows_sizes = windows_sizes

    @abstractmethod
    def plot(self):
        pass

    @abstractmethod
    def save(self):
        pass