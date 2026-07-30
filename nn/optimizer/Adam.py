import numpy as np
from nn.optimizer.Optimizer import Optimizer

class Adam(Optimizer):

    def __init__(self, learning_rate=0.001, momentum_coefficient_1=0.9, momentum_coefficient_2=0.999, clip_threshold=1):
        super().__init__(learning_rate, clip_threshold)
        self.momentum_coefficient_1 = momentum_coefficient_1
        self.momentum_coefficient_2 = momentum_coefficient_2
        self.m_weights_momentum = None
        self.m_biases_momentum = None
        self.v_weights_momentum = None
        self.v_biases_momentum = None
        self.t = 0
        self.name = 'Adam'

    def initialize(self, layer):
        self.m_weights_momentum = np.zeros(layer.weights.shape)
        self.m_biases_momentum = np.zeros(layer.biases.shape)
        self.v_weights_momentum = np.zeros(layer.weights.shape)
        self.v_biases_momentum = np.zeros(layer.biases.shape)

    def apply_regularization(self, regularization, layer):
        layer.weights_grad += regularization.backward(layer.weights)

    def optimize(self, layer):
        self.t += 1

        self.m_weights_momentum = self.momentum_coefficient_1 * self.m_weights_momentum + (1 - self.momentum_coefficient_1) * layer.weights_grad
        self.m_biases_momentum = self.momentum_coefficient_1 * self.m_biases_momentum + (1 - self.momentum_coefficient_1) * layer.biases_grad

        self.v_weights_momentum = self.momentum_coefficient_2 * self.v_weights_momentum + (1 - self.momentum_coefficient_2) * layer.weights_grad**2
        self.v_biases_momentum = self.momentum_coefficient_2 * self.v_biases_momentum + (1 - self.momentum_coefficient_2) * layer.biases_grad**2

        m_weights_hat = self.m_weights_momentum / (1 - self.momentum_coefficient_1**self.t)
        m_biases_hat = self.m_biases_momentum / (1 - self.momentum_coefficient_1**self.t)

        v_weights_hat = self.v_weights_momentum / (1 - self.momentum_coefficient_2**self.t)
        v_biases_hat = self.v_biases_momentum / (1 - self.momentum_coefficient_2**self.t)

        epsilon = 1e-8
        layer.weights -= self.learning_rate * m_weights_hat / (np.sqrt(v_weights_hat) + epsilon)
        layer.biases -= self.learning_rate * m_biases_hat / (np.sqrt(v_biases_hat) + epsilon)