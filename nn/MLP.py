import numpy as np

from nn.activation.Relu import Relu
from nn.activation.Sigmoid import Sigmoid
from nn.activation.Softplus import Softplus
from nn.activation.Tanh import Tanh
from nn.initializer.He import He
from nn.initializer.Xavier import Xavier
from nn.layer.DenseLayer import DenseLayer
from nn.layer.SigmoidLayer import SigmoidLayer
from nn.loss.BinaryCrossEntropy import BinaryCrossEntropy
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

    def _initialize_optimizer(self, optimizer_name, learning_rate, momentum_coefficient):
        match optimizer_name:
            case 'gd':
                return GradientDescent(learning_rate=learning_rate)
            case 'gd momementum':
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

            match self.initializers[i]:
                case 'he':
                    init = He(prev_neurons, self.n_neurons_in_layers[i])
                case 'xavier':
                    init = Xavier(prev_neurons, self.n_neurons_in_layers[i])

            if i == len(self.n_neurons_in_layers) - 1:
                if self.activation_functions[i] == 'sigmoid':
                    layer = SigmoidLayer(prev_neurons, self.n_neurons_in_layers[i], activation, optimizer)
                    init.initialize(layer)
                    layer.optimizer.initialize(layer)
                    self.layers.append(layer)

                elif activation == 'softmax':
                    pass
                    #self.layers.append(SoftmaxLayer(prev_neurons, neurons, activation, m))

            else:
                layer = DenseLayer(prev_neurons, self.n_neurons_in_layers[i], activation, optimizer)
                init.initialize(layer)
                layer.optimizer.initialize(layer)
                self.layers.append(layer)

            prev_neurons = self.n_neurons_in_layers[i]

        self.layers_initialized = True

    def _backward(self, y, batch_size):
        grad = y
        for layer in reversed(self.layers):
            grad = layer.backward(grad, batch_size)

    def _forward(self, X):
        value = X.T
        for layer in self.layers:
            value = layer.forward(value)

        return value

    def fit(self, X, y):
        if not self.layers_initialized:
            self._initialize_layers(X)

        batch_size = X.shape[0]

        for epoch in range(self.n_epochs):
            y_pred = self._forward(X)
            self.errors.append(self.loss.value(y, y_pred))
            self._backward(y, batch_size)

            for layer in self.layers:
                layer.optimize()

        self.is_fitted = True
        return self

    def predict(self, X):
        if self.is_fitted:
            return self._forward(X).T > self.threshold
        return None