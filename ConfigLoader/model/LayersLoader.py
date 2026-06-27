from nn.activation.LeakyReLU import LeakyReLu
from nn.activation.ReLU import ReLU
from nn.activation.Sigmoid import Sigmoid
from nn.activation.Softplus import Softplus
from nn.activation.Tanh import Tanh
from nn.initializer.He import He
from nn.initializer.Xavier import Xavier

class LayersLoader:

    def __init__(self):
        self.available_initializers = ["he", "xavier"]
        self.available_activation_functions = ["relu", "leaky_relu", "sigmoid", "tanh", "softplus"]

    def _load_initializer(self, initializer):
        if not initializer in self.available_initializers:
            raise ValueError("Unknown initializer '{}'".format(initializer))

        match initializer:
            case "he":
                return He()
            case "xavier":
                return Xavier()

        return None

    def _load_neurons_amount(self, neurons):
        if not isinstance(neurons, int):
            raise TypeError("Neuron amount must be an integer")

        if neurons <= 0:
            raise ValueError("Neuron amount must be greater than zero")

        return neurons

    def _load_activation_function(self, activation_function):
        if not activation_function in self.available_activation_functions:
            raise ValueError("Activation function must be one of {}".format(self.available_activation_functions))

        match activation_function:
            case "relu":
                return ReLU()
            case "leaky_relu":
                return LeakyReLu()
            case "sigmoid":
                return Sigmoid()
            case "tanh":
                return Tanh()
            case "softplus":
                return Softplus()

        return None

    def load_layers(self, layers_config):
        layers = []

        try:
            for i, layer in enumerate(layers_config):
                neurons = layer["n_neurons"]
                neurons = self._load_neurons_amount(neurons)

                initializer = layer["initializer"]
                initializer = self._load_initializer(initializer)

                activation = layer["activation"]
                activation = self._load_activation_function(activation)

                layers.append([neurons, initializer, activation])

        except KeyError as e:
            raise KeyError(str(e))
        except ValueError as e:
            raise ValueError(str(e))
        except TypeError as e:
            raise TypeError(str(e))

        return layers

    def load_default_layers(self):
        print("Default layers will be loaded")
        return [[100, ReLU(), He()], [100, ReLU(), He()]]