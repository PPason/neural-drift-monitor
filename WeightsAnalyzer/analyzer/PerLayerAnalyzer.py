from Monitor.PerLayer import PerLayer
from WeightsAnalyzer.analyzer.Analyzer import Analyzer
from WeightsAnalyzer.analyzer.Layer import Layer

class PerLayerAnalyzer(Analyzer, PerLayer):

    def __init__(self):
        super().__init__()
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
            layer.update_weights(weight)

    def get_metrics(self):
        return {layer.n_of_layer:
            {
            "velocity": layer.velocities,
            "acceleration": layer.accelerations,
            "cosine_similarity": layer.cosine_similarities,
            "ema_velocity": layer.ema_velocities,
            "one_minus_similarity": layer.one_minus_similarities
            }
            for layer in self._layers}

    def get_last_metrics(self):
        return {layer.n_of_layer:
            {
                "velocity": layer.velocities[-1],
                "acceleration": layer.accelerations[-1],
                "cosine_similarity": layer.cosine_similarities[-1],
                "ema_velocity": layer.ema_velocities[-1],
                "one_minus_similarity": layer.one_minus_similarities[-1]
            }
            for layer in self._layers}