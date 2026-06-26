from collections import deque

import numpy as np

class Layer:

    def __init__(self, n_of_layer, delta_t=1):
        self.n_of_layer = n_of_layer

        self.delta_w_t = None
        self.delta_w_t_minus_1 = None

        self._alpha = 0.1
        self._ema_v = None

        self.t = 0
        self.delta_t = delta_t

        self.history = deque(maxlen=self.delta_t + 2)

        self.velocities = []
        self.accelerations = []
        self.cosine_similarities = []
        self.ema_velocities = []

        self.weights_history = None

    def update_weights(self, weights):
        self.history.append(weights.copy())

        if self.weights_history is None:
            self.weights_history = weights
        else:
            self.weights_history = np.vstack((self.weights_history, weights))

        self.t += 1

        if self.t >= self.delta_t + 2:
            self._update_deltas()

    def _update_deltas(self):
        k = self.delta_t

        w_t = self.history[-1]
        w_t_minus_1 = self.history[-2]

        w_t_k = self.history[-1 - k]
        w_t_minus_1_k = self.history[-2 - k]

        self.delta_w_t = w_t - w_t_k
        self.delta_w_t_minus_1 = w_t_minus_1 - w_t_minus_1_k

    def cosine_similarity(self):
        if self.t < self.delta_t + 2:
            self.cosine_similarities.append(np.nan)
            return

        denominator = (
                (np.linalg.norm(self.delta_w_t) + 1e-7)
                * (np.linalg.norm(self.delta_w_t_minus_1) + 1e-7)
        )

        cos_sim = np.sum(self.delta_w_t * self.delta_w_t_minus_1) / denominator

        self.cosine_similarities.append(cos_sim)

    def ema_velocity(self):
        if self.t < self.delta_t + 2:
            self.ema_velocities.append(np.nan)
            return

        if self._ema_v is None:
            self._ema_v = self.velocities[-1]

        self._ema_v = self._alpha * np.linalg.norm(self.delta_w_t) + (1 - self._alpha) * self._ema_v

        self.ema_velocities.append(self._ema_v)

    def velocity(self):
        if self.t < self.delta_t + 2:
            self.velocities.append(np.nan)
            return

        velocity = np.linalg.norm(self.delta_w_t)

        self.velocities.append(velocity)

    def acceleration(self):
        if self.t < self.delta_t + 2:
            self.accelerations.append(np.nan)
            return

        acceleration = np.linalg.norm(self.delta_w_t - self.delta_w_t_minus_1)

        self.accelerations.append(acceleration)