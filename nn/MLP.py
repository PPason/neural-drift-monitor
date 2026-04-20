from colorsys import yiq_to_rgb

import numpy as np

from nn.activation.LeakyReLu import LeakyRelu
from nn.activation.Relu import Relu
from nn.activation.Sigmoid import Sigmoid
from nn.activation.Softplus import Softplus
from nn.activation.Tanh import Tanh
from nn.initializer.He import He
from nn.initializer.Xavier import Xavier
from nn.layer.DenseLayer import DenseLayer
from nn.loss.BinaryCrossEntropy import BinaryCrossEntropy
from nn.loss.MSE import MSE
from nn.optimizer.GradientDescent import GradientDescent
from nn.optimizer.GradientDescentMomentum import GradientDescentMomentum

class MLP:
    def __init__(self, learning_rate, threshold, n_epochs, optimizer_name, loss_name, momentum_coefficient=0):
        self.n_epochs = n_epochs
        self.learning_rate = learning_rate
        self.optimizer_name = optimizer_name
        #self.optimizer = None
        #self._initialize_optimizer(optimizer_name, learning_rate)
        self.momentum_coefficient = momentum_coefficient
        self.layers = []
        self.threshold = threshold
        self.n_neurons_in_layers = []
        self.activation_functions = []
        self.initializers = []
        self.layers_initialized = False
        self.errors = []
        self.loss = None
        self._initializer_loss_function(loss_name)
        self.is_fitted = False

    def add_layer(self, n_neurons, activation_function, initializer):
        self.n_neurons_in_layers.append(n_neurons)
        self.activation_functions.append(activation_function)
        self.initializers.append(initializer)

    def show_layers(self):
        for i in range(len(self.initializers)):
            print(f"Layer {i}: {self.n_neurons_in_layers[i]}, {self.activation_functions[i]}, {self.initializers[i]}")

    def show_shapes(self):
        i = 0
        for layer in self.layers:
            print(f"Layer {i}")
            print(f"weights: {layer.weights.shape}")
            print(f"bias: {layer.biases.shape}")
            i += 1

    def _initializer_loss_function(self, loss_name):
        match loss_name:
            case "binary cross entropy":
                self.loss = BinaryCrossEntropy()
            case "mse":
                self.loss = MSE()

    def _initialize_optimizer(self, optimizer_name, learning_rate, momentum_coefficient):
        match optimizer_name:
            case 'gd':
                return GradientDescent(learning_rate=learning_rate)
            case 'gd momentum':
                return GradientDescentMomentum(learning_rate=learning_rate, momentum_coefficient=momentum_coefficient)
        return None

    def _initialize_layers(self, X):
        prev_neurons = X.shape[1]
        activation = None
        init = None
        optimizer = None

        for i in range(len(self.n_neurons_in_layers)):
            optimizer = self._initialize_optimizer(self.optimizer_name, self.learning_rate, self.momentum_coefficient)

            match self.activation_functions[i]:
                case 'relu':
                   activation = Relu()
                case 'sigmoid':
                    activation = Sigmoid()
                case 'tanh':
                    activation = Tanh()
                case 'softplus':
                    activation = Softplus()
                case 'leaky relu':
                    activation = LeakyRelu()

            match self.initializers[i]:
                case 'he':
                    init = He(prev_neurons, self.n_neurons_in_layers[i])
                case 'xavier':
                    init = Xavier(prev_neurons, self.n_neurons_in_layers[i])

            layer = DenseLayer(prev_neurons, self.n_neurons_in_layers[i], activation, optimizer)
            init.initialize(layer)
            layer.optimizer.initialize(layer)
            self.layers.append(layer)

            prev_neurons = self.n_neurons_in_layers[i]

        self.layers_initialized = True

    def _backward(self, grad, batch_size):
        for layer in reversed(self.layers):
            grad = layer.backward(grad, batch_size)

    def _forward(self, X):
        value = X
        for layer in self.layers:
            value = layer.forward(value)

        return value

    def _predict_forward(self, X):
        value = X
        for layer in self.layers:
            value = layer.predict_forward(value)

        return value

    def fit(self, X, y):
        if not self.layers_initialized:
            self._initialize_layers(X)

        y = y.reshape(-1, 1)

        batch_size = X.shape[0]

        for epoch in range(self.n_epochs):
            y_pred = self._forward(X)

            error = self.loss.value(y, y_pred)
            self.errors.append(error)

            grad = self.loss.backward(y, y_pred)

            self._backward(grad, batch_size)

            for layer in self.layers:
                layer.optimizer.clip(layer)
                layer.optimize()

        self.is_fitted = True
        return self

    def predict(self, X):
        if self.is_fitted:
            predictions = self._predict_forward(X)
            if self.activation_functions[-1] == 'sigmoid':
                return predictions > self.threshold
            return predictions
        return None