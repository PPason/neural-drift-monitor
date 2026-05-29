from Visualizer.utils.filters.Filter import Filter

class EmptyFilter(Filter):

    def __init__(self, attribute=None):
        super().__init__(attribute)

    def check_attribute(self):
        pass

    def filter(self, data):
        return data