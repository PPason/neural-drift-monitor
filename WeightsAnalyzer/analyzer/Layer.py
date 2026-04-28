import numpy as np

# TO-DO
# dodac cosine similarity

class Layer:

    def __init__(self, n_of_layer):
        self.n_of_layer = n_of_layer
        self._weights = None
        self._prev_weights = None
        self._weights_inited = False
        self._v = 0
        self._prev_v = 0
        self.velocities = []
        self.accelerations = []

    def set_new(self, weights):
        if not self._weights_inited:
            self._init_weights(weights.shape)

        self._prev_weights = self._weights.copy()
        self._weights = weights.copy()

        #print(f"prev_wagi:layer {self.n_of_layer} {self._prev_weights}")
        #print(f"wagi: layer {self.n_of_layer} {self._weights}")
        #print(self._prev_weights == self._weights)

    def _init_weights(self, weights_shape):
        self._prev_weights = np.zeros(weights_shape)
        self._weights = np.zeros(weights_shape)
        self._weights_inited = True

    def _update_velocities(self, velocity):
        tmp = self._v
        self._v = velocity
        self._prev_v = tmp

    def velocity(self):

        #print(f"{self.n_of_layer}, v: {self._v}")
        #print(f"{self.n_of_layer}, prev_vi: {self._prev_v}")

        #print(self._weights == self._prev_weights)

        velocity = np.linalg.norm(self._weights - self._prev_weights)

        #print(f"layer n_of_layer: {self.n_of_layer}, velocity: {velocity}")

        self.velocities.append(velocity)

        self._update_velocities(velocity)

    def acceleration(self):
        a = self._v - self._prev_v
        self.accelerations.append(a)