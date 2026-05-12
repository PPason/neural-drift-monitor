from Visualizer.utils.DiminsionalityReduction.DimensionalityReductor import DimensionalityReductor

from sklearn.manifold import TSNE

class PrincipleComponentAnalysis(DimensionalityReductor):

    def __init__(self, n_components):
        super().__init__(n_components)

    def fit_transform(self, X):
        tsne = TSNE(n_components=self.n_components)
        return tsne.fit_transform(X)