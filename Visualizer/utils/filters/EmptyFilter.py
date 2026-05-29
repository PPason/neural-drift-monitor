from Visualizer.utils.filters.Filter import Filter

class EmptyFilter(Filter):

    def __init__(self):
        super().__init__()

    def filter(self, data, attribute=None):
        return data