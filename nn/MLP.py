import numpy as np

from nn.activation.Relu import Relu
from nn.activation.Sigmoid import Sigmoid
from nn.activation.Softplus import Softplus
from nn.activation.Tanh import Tanh
from nn.initializer.He import He
from nn.initializer.Xavier import Xavier
from nn.layer.DenseLayer import DenseLayer
from nn.layer.SigmoidLayer import SigmoidLayer
from nn.optimizer.GradientDescent import GradientDescent

class MLP:
    def __init__(self, learning_rate, n_epochs, optimizer_name):
        self.n_epochs = n_epochs
        self._initialize_optimizer(optimizer_name, learning_rate)
        self.optimizer = None
        self.layers = []
        self.n_neurons_in_layers = []
        self.activation_functions = []
        self.initializers = []
        self.layers_initialized = False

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
            # bias = 0
            # print(f"bias: {len(layer.biases)}")
            i += 1

    def submit(self, X):
        self._initialize_layers(X)

    def _initialize_optimizer(self, optimizer_name, learning_rate):
        match optimizer_name:
            case 'gd':
                self.optimizer = GradientDescent(learning_rate=learning_rate)

    def _initialize_layers(self, X):
        prev_neurons = X.shape[1]
        m = X.shape[0]
        activation = None
        init = None

        for i in range(len(self.n_neurons_in_layers)):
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
                #print("last")
                if self.activation_functions[i] == 'sigmoid':
                    layer = SigmoidLayer(prev_neurons, self.n_neurons_in_layers[i], activation, m)
                    init.initialize(layer)
                    self.layers.append(layer)

                elif activation == 'softmax':
                    pass
                    #self.layers.append(SoftmaxLayer(prev_neurons, neurons, activation, m))

            else:
                #print("nie last")
                layer = DenseLayer(prev_neurons, self.n_neurons_in_layers[i], activation, m)
                init.initialize(layer)
                self.layers.append(layer)

            prev_neurons = self.n_neurons_in_layers[i]

        self.layers_initialized = True

    def _backward(self, y):
        grad = y
        i = 0
        for layer in reversed(self.layers):
            print(i)
            grad = layer.backward(grad)
            i += 1

    def _forward(self, X):
        value = X.T
        for layer in self.layers:
            value = layer.forward(value)

        return value

    def fit(self, X, y):
        if not self.layers_initialized:
            self._initialize_layers(X)

        for epoch in range(self.n_epochs):
            self._forward(X)
            self._backward(y)

            for layer in self.layers:
                self.optimizer.optimize(layer)

    def predict(self, X):
        pass