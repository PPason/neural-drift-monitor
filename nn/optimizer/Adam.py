import numpy as np
from nn.optimizer.Optimizer import Optimizer

class Adam(Optimizer):

    def __init__(self, learning_rate, momentum_coefficient_1, momentum_coefficient_2):
        super().__init__(learning_rate)
        self.momentum_coefficient_1 = momentum_coefficient_1
        self.momentum_coefficient_2 = momentum_coefficient_2
        self.m_weights_momentum = None
        self.m_biases_momentum = None
        self.v_weights_momentum = None
        self.v_biases_momentum = None
        self.t = 1

    def initialize(self, layer):
        self.m_weights_momentum = np.zeros_like(layer.weights.shape)
        self.m_biases_momentum = np.zeros_like(layer.biases.shape)
        self.v_weights_momentum = np.zeros_like(layer.weights.shape)
        self.v_biases_momentum = np.zeros_like(layer.biases.shape)

    def optimize(self, layer):
        # TO - DO

        self.t += 1

    def clip(self):
        pass