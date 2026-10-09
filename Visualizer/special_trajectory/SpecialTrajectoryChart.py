from abc import abstractmethod
from Visualizer.Chart import Chart

class SpecialTrajectoryChart(Chart):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, every_nth=1, show=True):
        super().__init__(cut_first_n_chunks, show=show)
        self.n_layers = n_layers
        self.every_nth = every_nth
        self.loss = None

    @abstractmethod
    def plot(self):
        pass

    @abstractmethod
    def add_weights(self, weights):
        pass

    @abstractmethod
    def save(self):
        pass