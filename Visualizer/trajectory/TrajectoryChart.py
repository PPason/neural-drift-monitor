from abc import abstractmethod
from Monitor.WeightsHistoryDemanding import WeightsHistoryDemanding
from Visualizer.Chart import Chart

class TrajectoryChart(Chart, WeightsHistoryDemanding):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, path="saved/charts/trajectories"):
        super().__init__(cut_first_n_chunks)
        self.n_layers = n_layers
        self.path = path

    @abstractmethod
    def plot(self):
        pass

    @abstractmethod
    def add_weights(self, weights):
        pass

    @abstractmethod
    def save(self):
        pass