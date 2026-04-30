import numpy as np

# TO - DO / DO ema dodac mechanizm z Adama

class Layer:

    def __init__(self, n_of_layer):
        self.n_of_layer = n_of_layer
        self._weights = None
        self._prev_weights = None
        self._weights_inited = False
        self._v = 0
        self._prev_v = 0
        self._ema_v = 0
        self._alpha = 0.1
        self.velocities = []
        self.accelerations = []
        self.cosine_similarities = []
        self.ema_velocities = []

    def update_weights(self, weights):
        if not self._weights_inited:
            self._init_weights(weights.shape)

        self._prev_weights = self._weights.copy()
        self._weights = weights.copy()

    def ultra_precise_init_update(self, weights):
        self._prev_weights = weights.copy()

    def init_update(self, weights):
        self._weights = weights.copy()
        self._weights_inited = True
        self._initial_metrics()

    # will happen if you haven't used init_update
    def _init_weights(self, weights_shape):
        self._prev_weights = np.zeros(weights_shape)
        self._weights = np.zeros(weights_shape)
        self._weights_inited = True

    def _update_velocities(self, velocity):
        tmp = self._v
        self._v = velocity
        self._prev_v = tmp

    def _initial_metrics(self):
        if self._prev_weights is None:
            velocity = np.linalg.norm(self._weights - 0)
        else:
            velocity = np.linalg.norm(self._weights - self._prev_weights)

        self.velocities.append(velocity)

        self._update_velocities(velocity)

        acceleration = self._v - self._prev_v
        self.accelerations.append(acceleration)

        cos_sim = np.sum(self._weights * self._prev_weights) / (np.linalg.norm(self._weights) * np.linalg.norm(self._prev_weights))
        self.cosine_similarities.append(cos_sim)

        self._ema_v = self._alpha * self._v + (1 - self._alpha) * self._ema_v
        self.ema_velocities.append(self._ema_v)

    def cosine_similarity(self):
        cos_sim = np.sum(self._weights * self._prev_weights)/(np.linalg.norm(self._weights) * np.linalg.norm(self._prev_weights))

        self.cosine_similarities.append(cos_sim)

    def ema_velocity(self):
        self._ema_v = self._alpha * self._v + (1 - self._alpha) * self._ema_v

        self.ema_velocities.append(self._ema_v)

    def velocity(self):
        velocity = np.linalg.norm(self._weights - self._prev_weights)

        self.velocities.append(velocity)

        self._update_velocities(velocity)

    def acceleration(self):
        acceleration = self._v - self._prev_v
        self.accelerations.append(acceleration)