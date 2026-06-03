from Visualizer.utils.filters.Filter import Filter

from scipy.ndimage import median_filter

class MedianFilter(Filter):

    def __init__(self, attribute=3):
        super().__init__(attribute)
        self.check_attribute()

    def check_attribute(self):
        if self.attribute is None:
            self.attribute = 3

    def filter(self, data):
        return median_filter(data, size=self.attribute)