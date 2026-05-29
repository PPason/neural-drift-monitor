from Visualizer.utils.filters.Filter import Filter

from scipy.ndimage import median_filter

class MedianFilter(Filter):

    def __init__(self):
        super().__init__()

    def filter(self, data, attribute=3):
        return median_filter(data, size=attribute)