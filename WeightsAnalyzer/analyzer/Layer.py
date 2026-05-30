import numpy as np

class Layer:

    def __init__(self, n_of_layer):
        self.n_of_layer = n_of_layer
        self._weights_t = None
        self._weights_t_minus_1 = None
        self._weights_t_minus_2 = None

        self._weights_inited = False

        self._alpha = 0.1

        self.t = 0

        self._ema_v = 0

        self.velocities = []
        self.accelerations = []
        self.cosine_similarities = []
        self.ema_velocities = []
        self.one_minus_similarities = []

    def update_weights(self, weights):
        if not self._weights_inited:
            self._init_weights(weights.shape)

        if self.t == 0:
            self._weights_t = weights.copy()

        if self.t == 1:
            self._weights_t_minus_1 = self._weights_t.copy()
            self._weights_t = weights.copy()

        if self.t >= 2:
            self._weights_t_minus_2 = self._weights_t_minus_1.copy()
            self._weights_t_minus_1 = self._weights_t.copy()
            self._weights_t = weights.copy()

        self.t += 1

    def _init_weights(self, weights_shape):
        self._weights_t_minus_1 = np.zeros(weights_shape)
        self._weights_t_minus_2 = np.zeros(weights_shape)
        self._weights_t = np.zeros(weights_shape)
        self._weights_inited = True

    def cosine_similarity(self):
        if self.t < 2:
            self.cosine_similarities.append(np.nan)

        cos_sim = (np.sum((self._weights_t - self._weights_t_minus_1) * (self._weights_t_minus_1 - self._weights_t_minus_2))/
                   (np.linalg.norm((self._weights_t - self._weights_t_minus_1)) * (np.linalg.norm((self._weights_t_minus_1 - self._weights_t_minus_2)) + 1e-7)))

        self.one_minus_similarities.append(1 - cos_sim)
        self.cosine_similarities.append(cos_sim)

    def ema_velocity(self):
        if self.t < 2:
            self.ema_velocities.append(np.nan)

        self._ema_v = self._alpha * np.linalg.norm((self._weights_t - self._weights_t_minus_1)) + (1 - self._alpha) * self._ema_v

        self.ema_velocities.append(self._ema_v)

    def velocity(self):
        if self.t < 2:
            self.velocities.append(np.nan)

        velocity = np.linalg.norm((self._weights_t - self._weights_t_minus_1))

        self.velocities.append(velocity)

    def acceleration(self):
        if self.t < 2:
            self.accelerations.append(np.nan)

        acceleration = np.linalg.norm((self._weights_t - self._weights_t_minus_1) - (self._weights_t_minus_1 - self._weights_t_minus_2))

        self.accelerations.append(acceleration)