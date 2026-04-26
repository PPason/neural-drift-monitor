import numpy as np

class Layer:

    def __init__(self, n_of_layer):
        self.n_of_layer = n_of_layer
        self._weights = None
        self._prev_weights = None
        self._v = 0
        self._prev_v = 0
        self.velocities = []
        self._a = 0
        self._prev_a = 0
        self.accelerations = []

    def set_new(self, weights):
        self._prev_weights = self._weights
        self._weights = weights

    def _update_velocities(self, velocity):
        self._prev_v = self._v
        self._v = velocity

    def _update_accelerations(self, acceleration):
        self._prev_a = self._a
        self._a = acceleration

    def velocity(self):
        velocity = np.linalg.norm(self._prev_weights - self._weights)
        self.velocities.append(velocity)

        self._update_velocities(velocity)

    def acceleration(self):
        a = self._v - self._prev_v
        self.accelerations.append(a)

        self._update_accelerations(a)