from Visualizer.utils.DiminsionalityReduction.DimensionalityReductor import DimensionalityReductor

from umap import UMAP

class UniformManifoldApproximationAndProjection(DimensionalityReductor):

    def __init__(self, n_components):
        super().__init__(n_components)

    def fit_transform(self, X):
        umap = UMAP(n_components=self.n_components)
        return umap.fit_transform(X)