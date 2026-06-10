import numpy as np
from Monitor.PerLayer import PerLayer
from WeightsAnalyzer.analyzer.Analyzer import Analyzer
from WeightsAnalyzer.analyzer.Layer import Layer

class PerLayerAnalyzer(Analyzer, PerLayer):

    def __init__(self, delta_t=1):
        super().__init__(delta_t)
        self._layers = []
        self.layers_inited = False

    def analyze(self, weights):
        if not self.layers_inited:
            self._init_layers(weights)

        self._update_weights(weights)

        for layer in self._layers:
            layer.velocity()
            layer.acceleration()
            layer.ema_velocity()
            layer.cosine_similarity()

    def _init_layers(self, weights):
        amount_of_layers = len(weights)

        for i in range(amount_of_layers):
            self._layers.append(Layer(i, self.delta_t))

        self.layers_inited = True

    def _update_weights(self, weights):
        for (weight, layer) in zip(weights, self._layers):
            layer.update_weights(np.ravel(weight))

    def get_delta_w_t(self):
        return {layer.n_of_layer:
            {
                "delta_w_t": layer.delta_w_t
            }
            for layer in self._layers}

    def get_delta_w_t_minus1(self):
        return {layer.n_of_layer:
            {
                "delta_w_t_minus1": layer.delta_w_t_minus_1
            }
            for layer in self._layers}

    def get_metrics(self):
        return {layer.n_of_layer:
            {
            "velocity": layer.velocities,
            "acceleration": layer.accelerations,
            "cosine_similarity": layer.cosine_similarities,
            "ema_velocity": layer.ema_velocities
            }
            for layer in self._layers}

    def get_last_metrics(self):
        return {layer.n_of_layer:
            {
                "velocity": layer.velocities[-1],
                "acceleration": layer.accelerations[-1],
                "cosine_similarity": layer.cosine_similarities[-1],
                "ema_velocity": layer.ema_velocities[-1]
            }
            for layer in self._layers}

    def get_weights_history(self):
        return {layer.n_of_layer:
            {
                "weights_history": layer.weights_history
            }
            for layer in self._layers}