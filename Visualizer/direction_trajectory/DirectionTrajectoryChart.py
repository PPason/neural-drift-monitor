from abc import abstractmethod
from Monitor.WeightsHistoryDemanding import WeightsHistoryDemanding
from Visualizer.Chart import Chart

class DirectionTrajectoryChart(Chart, WeightsHistoryDemanding):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, every_nth=1):
        super().__init__(cut_first_n_chunks)
        self.n_layers = n_layers
        self.every_nth = every_nth

    @abstractmethod
    def plot(self):
        pass

    @abstractmethod
    def add_weights(self, weights):
        pass

    @abstractmethod
    def save(self):
        pass