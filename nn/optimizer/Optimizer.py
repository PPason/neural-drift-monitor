import copy
from abc import abstractmethod

import numpy as np

class Optimizer:

    def __init__(self, learning_rate, clip_threshold):
        self.learning_rate = learning_rate
        self.clip_threshold = clip_threshold
        self.name = ''

    @abstractmethod
    def initialize(self, layer):
        pass

    @abstractmethod
    def optimize(self, layer):
        pass

    def copy(self):
        return copy.deepcopy(self)

    @abstractmethod
    def apply_regularization(self, regularization, layer):
        pass

    def clip(self, layer):
        total_norm = np.sqrt(
            np.sum(layer.weights_grad ** 2) +
            np.sum(layer.biases_grad ** 2)
        )

        if total_norm > self.clip_threshold:
            scale = self.clip_threshold / (total_norm + 1e-8)
            layer.weights_grad *= scale
            layer.biases_grad *= scale