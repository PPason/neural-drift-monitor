import numpy as np
from collections import deque

class Layer:

    def __init__(self, n_of_layer, delta_t):
        self.n_of_layer = n_of_layer
        self._weights_t = None
        self._weights_t_minus_delta_t = None
        self.delta_t = delta_t
        self.t = 0

        self._weights_inited = False

        self.history = deque(maxlen=self.delta_t)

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

        self._weights_t = weights.copy()

        if self.t < self.delta_t:
            if self.t == 0:
                self._weights_t_minus_delta_t = weights.copy()
        else:
            self._weights_t_minus_delta_t = self.history[0]

        self.history.append(self._weights_t.copy())

        self.t += 1

    def _init_weights(self, weights_shape):
        self._weights_t_minus_delta_t = np.zeros(weights_shape)
        self._weights_t = np.zeros(weights_shape)
        self._weights_inited = True

    def _update_velocities(self, velocity):
        tmp = self._v
        self._v = velocity
        self._prev_v = tmp

    def cosine_similarity(self):
        if self.t <= self.delta_t:
            self.cosine_similarities.append(np.nan)
            return

        cos_sim = np.sum(self._weights_t * self._weights_t_minus_delta_t)/(np.linalg.norm(self._weights_t) * (np.linalg.norm(self._weights_t_minus_delta_t)) + 1e-7)

        self.cosine_similarities.append(cos_sim)

    def ema_velocity(self):
        if self.t <= self.delta_t:
            self.ema_velocities.append(np.nan)
            return

        self._ema_v = self._alpha * self._v + (1 - self._alpha) * self._ema_v

        self.ema_velocities.append(self._ema_v)

    def velocity(self):
        if self.t <= self.delta_t:
            self.velocities.append(np.nan)
            return

        velocity = np.linalg.norm(self._weights_t - self._weights_t_minus_delta_t) / self.delta_t

        self.velocities.append(velocity)

        self._update_velocities(velocity)

    def acceleration(self):
        if self.t <= self.delta_t:
            self.accelerations.append(np.nan)
            return

        acceleration = self._v - self._prev_v

        self.accelerations.append(acceleration)