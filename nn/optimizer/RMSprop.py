import numpy as np

from nn.optimizer.Optimizer import Optimizer

class RMSprop(Optimizer):
    def __init__(self, learning_rate=0.001, gamma=0.9, clip_threshold=1):
        super().__init__(learning_rate, clip_threshold)
        self.gamma = gamma
        self.name = 'RMSprop'
        self.ema_weights = None
        self.ema_biases = None

    def initialize(self, layer):
        self.ema_weights = np.zeros(layer.weights_grad.shape)
        self.ema_biases = np.zeros(layer.biases_grad.shape)

    def apply_regularization(self, regularization, layer):
        layer.weights_grad += regularization.backward(layer.weights)

    def optimize(self, layer):
        epsilon = 1e-8

        self.ema_weights = self.gamma * self.ema_weights + (1 - self.gamma) * layer.weights_grad**2
        self.ema_biases = self.gamma * self.ema_biases + (1 - self.gamma) * layer.biases_grad ** 2

        layer.weights -= self.learning_rate/np.sqrt(self.ema_weights + epsilon) * layer.weights_grad
        layer.biases -= self.learning_rate/np.sqrt(self.ema_biases + epsilon) * layer.biases_grad