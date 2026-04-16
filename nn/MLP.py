import numpy as np
from nn.optimizer.GradientDescent import GradientDescent

class MLP:
    def __init__(self, learning_rate, n_epochs, n_neurons_in_layers, optimizer_name):
        self.n_epochs = n_epochs
        self._initialize_optimizer(optimizer_name, learning_rate)
        self.optimizer = None

    def _initialize_optimizer(self, optimizer_name, learning_rate):
        match optimizer_name:
            case 'gd':
                self.optimizer = GradientDescent(learning_rate=learning_rate)

    def _initialize_layers(self):
        pass

    def fit(self, X, y):
        for epoch in range(self.n_epochs):
            pass

    def predict(self, X):
        pass