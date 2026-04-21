import copy
from abc import abstractmethod

import numpy as np

class Optimizer:

    def __init__(self, learning_rate, clip_threshold=0.1):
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

    def clip(self, layer):
        weights_grad_norm = np.linalg.norm(layer.weights_grad)
        biases_grad_norm = np.linalg.norm(layer.biases_grad)

        if weights_grad_norm > self.clip_threshold:
            layer.weights_grad = self.clip_threshold * layer.weights_grad / weights_grad_norm

        if biases_grad_norm > self.clip_threshold:
            layer.biases_grad = self.clip_threshold * layer.biases_grad / biases_grad_norm