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

    def get_last_velocity(self):
        last_velocities = []

        for layer in self._layers:
            last_velocities.append(layer.velocities[-1])

        return np.array(last_velocities)

    def get_accelerations(self):
        accelerations = []

        for layer in self._layers:
            accelerations.append(layer.accelerations)

        return np.array(accelerations)

    def get_last_acceleration(self):
        last_accelerations = []

        for layer in self._layers:
            last_accelerations.append(layer.accelerations[-1])

        return np.array(last_accelerations)

    def get_cosine_similarities(self):
        cosine_similarities = []

        for layer in self._layers:
            cosine_similarities.append(layer.cosine_similarities)

        return np.array(cosine_similarities)

    def get_last_cosine_similarity(self):
        last_cosine_similarity = []

        for layer in self._layers:
            last_cosine_similarity.append(layer.cosine_similarities[-1])

        return np.array(last_cosine_similarity)

    def get_ema_velocities(self):
        ema_velocities = []

        for layer in self._layers:
            ema_velocities.append(layer.ema_velocities)

        return np.array(ema_velocities)

    def get_last_ema_velocity(self):
        last_ema_velocity = []

        for layer in self._layers:
            last_ema_velocity.append(layer.ema_velocities[-1])

        return np.array(last_ema_velocity)

    def _flatten(self, weights):
        return np.concatenate([x.ravel() for x in weights])

    def _update_weights(self, weights):
        if self.type == "per_layer":
            for (weight, layer) in zip(weights, self._layers):
                layer.update_weights(weight)
        else:
            self._layers[0].update_weights(self._flatten(weights))

    def ultra_precise_initial_analyze(self, weights):
        if self.type == "per_layer":
            for (weight, layer) in zip(weights, self._layers):
                layer.ultra_precise_init_update(weight)
        else:
            self._layers[0].ultra_precise_init_update(self._flatten(weights))

    def initial_analyze(self, weights):
        if self.type == "per_layer":
            for (weight, layer) in zip(weights, self._layers):
                layer.init_update(weight)
        else:
            self._layers[0].init_update(self._flatten(weights))

    def analyze(self, weights):
        self._update_weights(weights)

        for layer in self._layers:
            layer.velocity()
            layer.acceleration()
            layer.ema_velocity()
            layer.cosine_similarity()