from Visualizer.utils.filters.Filter import Filter

from scipy.ndimage import gaussian_filter

class GaussianFilter(Filter):

    def __init__(self, attribute=1):
        super().__init__(attribute)
        self.check_attribute()

    def check_attribute(self):
        if self.attribute is None:
            self.attribute = 1

    def filter(self, data):
        return gaussian_filter(data, sigma=self.attribute)