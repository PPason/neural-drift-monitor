from WeightsAnalyzer.analyzer.Layer import Layer
from WeightsAnalyzer.util.Splitter import Splitter

class Analyzer:

    def __init__(self, n_layers, type="per_layer"):
        self.n_layers = n_layers
        self.type = type
        self.layers = []
        self._splitter = Splitter()
        self._init_layers()

    def _init_layers(self):
        for i in range(self.n_layers):
            self.layers.append(Layer(i))

    def analyze(self, weights):
        self._splitter.split(weights, self.layers)

        for layer in self.layers:
            layer.velocity()
            layer.acceleration()