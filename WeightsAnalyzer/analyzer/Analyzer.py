from WeightsAnalyzer.analyzer.Layer import Layer
from WeightsAnalyzer.util.Splitter import Splitter
import numpy as np

class Analyzer:

    def __init__(self, n_layers, type="per_layer"):
        self.n_layers = n_layers
        self.type = type
        self._layers = []
        self._splitter = Splitter()
        self._init_layers()

    def _init_layers(self):
        for i in range(self.n_layers):
            self._layers.append(Layer(i))

    def get_velocities(self):
        velocities = []

        for layer in self._layers:
            velocities.append(layer.velocities)

        return np.array(velocities)

    def get_accelerations(self):
        accelerations = []

        for layer in self._layers:
            accelerations.append(layer.accelerations)

        return np.array(accelerations)

    def analyze(self, weights):
        self._splitter.split(weights, self._layers)

        for layer in self._layers:
            layer.velocity()
            layer.acceleration()