import numpy as np
from nn.optimizer.Optimizer import Optimizer

class GradientDescentMomentum(Optimizer):

    def __init__(self, learning_rate=0.001, momentum_coefficient=0.9, clip_threshold=1):
        super().__init__(learning_rate, clip_threshold)
        self.momentum_coefficient = momentum_coefficient
        self.weights_momentum = None
        self.biases_momentum = None
        self.name ='GradientDescentMomentum'

    def apply_regularization(self, regularization, layer):
        layer.weights_grad += regularization.backward(layer.weights)

    def initialize(self, layer):
        self.weights_momentum = np.zeros(layer.weights.shape)
        self.biases_momentum = np.zeros(layer.biases.shape)

    def optimize(self, layer):
        self.weights_momentum = self.momentum_coefficient * self.weights_momentum + self.learning_rate * layer.weights_grad
        self.biases_momentum = self.momentum_coefficient * self.biases_momentum + self.learning_rate * layer.biases_grad

        layer.weights -= self.weights_momentum
        layer.biases -= self.biases_momentum