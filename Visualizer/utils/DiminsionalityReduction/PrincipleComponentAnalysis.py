from Visualizer.utils.DiminsionalityReduction.DimensionalityReductor import DimensionalityReductor

from sklearn.decomposition import PCA

class PrincipleComponentAnalysis(DimensionalityReductor):

    def __init__(self, n_components):
        super().__init__(n_components)
        self._param = None

    def fit_transform(self, X):
        pca = PCA(n_components=self.n_components)
        return pca.fit_transform(X)