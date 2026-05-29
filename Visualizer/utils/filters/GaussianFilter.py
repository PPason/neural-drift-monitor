from Visualizer.utils.filters.Filter import Filter

from scipy.ndimage import gaussian_filter

class GaussianFilter(Filter):

    def __init__(self):
        super().__init__()

    def filter(self, data, attribute=1):
        return gaussian_filter(data, sigma=attribute)