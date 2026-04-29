from WeightsAnalyzer.analyzer.Layer import Layer
import numpy as np

class Analyzer:

    def __init__(self, n_layers, type="per_layer"):
        self.n_layers = n_layers
        self.type = type
        self._layers = []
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

    def _update_weights(self, weights):
        for (weight, layer) in zip(weights, self._layers):
            layer.update_weights(weight)

    def ultra_precise_initial_analyze(self, weights):
        for (weight, layer) in zip(weights, self._layers):
            layer.ultra_precise_init_update(weight)

    def initial_analyze(self, weights):
        for (weight, layer) in zip(weights, self._layers):
            layer.init_update(weight)

    def analyze(self, weights):
        self._update_weights(weights)

        for layer in self._layers:
            layer.velocity()
            layer.acceleration()