from abc import abstractmethod

from Monitor.WeightsHistoryDemanding import WeightsHistoryDemanding
from Visualizer.Chart import Chart
from Visualizer.utils.DiminsionalityReduction.PrincipleComponentAnalysis import PrincipleComponentAnalysis
from Visualizer.utils.DiminsionalityReduction.UniformManifoldApproximationAndProjection import \
    UniformManifoldApproximationAndProjection
from Visualizer.utils.DiminsionalityReduction.tSNE import tSNE

class TrajectoryChart(Chart, WeightsHistoryDemanding):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, method='pca', path="saved/charts/trajectories"):
        super().__init__(cut_first_n_chunks)
        self.n_layers = n_layers
        self.method = method
        self._init_dimensionality_reductor()
        self.path = path

    def _init_dimensionality_reductor(self):
        match self.method:
            case "pca":
                self.dimensionality_reductor = PrincipleComponentAnalysis(n_components=2)
            case "tsne":
                self.dimensionality_reductor = tSNE(n_components=2)
            case "umap":
                self.dimensionality_reductor = UniformManifoldApproximationAndProjection(n_components=2)

    @abstractmethod
    def plot(self):
        pass

    @abstractmethod
    def add_weights(self, weights):
        pass

    @abstractmethod
    def save(self):
        pass