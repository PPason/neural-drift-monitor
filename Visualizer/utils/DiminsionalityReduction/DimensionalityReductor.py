from abc import abstractmethod

class DimensionalityReductor:

    def __init__(self, n_components):
        self.n_components = n_components

    @abstractmethod
    def fit_transform(self, X):
        pass

    @abstractmethod
    def get_info(self):
        pass