import numpy as np
from nn.optimizer.Optimizer import Optimizer

class AdaGrad(Optimizer):
    def __init__(self, learning_rate=0.01, clip_threshold=1):
        super().__init__(learning_rate, clip_threshold)
        self.name = 'AdaGrad'
        self.G_weights = None
        self.G_biases = None

    def apply_regularization(self, regularization, layer):
        layer.weights_grad += regularization.backward(layer.weights)

    def initialize(self, layer):
        self.G_weights = np.zeros(layer.weights_grad.shape).astype(np.float64)
        self.G_biases = np.zeros(layer.biases_grad.shape).astype(np.float64)

    def optimize(self, layer):
        epsilon = 1e-8

        self.G_weights += layer.weights_grad**2
        self.G_biases += layer.biases_grad**2

        layer.weights -= self.learning_rate/np.sqrt(self.G_weights + epsilon) * layer.weights_grad
        layer.biases -= self.learning_rate/np.sqrt(self.G_biases + epsilon) * layer.biases_grad