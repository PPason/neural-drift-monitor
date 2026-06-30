class LayersValidator:

    def __init__(self):
        self.available_initializers = ["he", "xavier"]
        self.available_activation_functions = ["relu", "leaky_relu", "sigmoid", "tanh", "softplus"]

    def _validate_initializer(self, initializer):
        if not initializer in self.available_initializers:
            raise ValueError("Unknown initializer '{}'".format(initializer))

        return True

    def _validate_neurons_amount(self, neurons):
        if not isinstance(neurons, int):
            raise TypeError("Neuron amount must be an integer")

        if neurons <= 0:
            raise ValueError("Neuron amount must be greater than zero")

        return True

    def _validate_activation_function(self, activation_function):
        if not activation_function in self.available_activation_functions:
            raise ValueError("Activation function must be one of {}".format(self.available_activation_functions))

        return True

    def validate_layers(self, layers_config):
            for i, layer in enumerate(layers_config):
                try:
                    neurons = layer["n_neurons"]
                    self._validate_neurons_amount(neurons)
                except KeyError:
                    raise KeyError(f"Layer {i}: field n_neurons is missing")
                except ValueError as e:
                    raise ValueError(str(e))
                except TypeError as e:
                    raise TypeError(str(e))

                try:
                    initializer = layer["initializer"]
                    self._validate_initializer(initializer)
                except KeyError:
                    raise KeyError(f"Layer {i}: field initializer is missing")
                except ValueError as e:
                    raise ValueError(str(e))
                except TypeError as e:
                    raise TypeError(str(e))

                try:
                    activation = layer["activation"]
                    self._validate_activation_function(activation)
                except KeyError:
                    raise KeyError(f"Layer {i}: field activation is missing")
                except ValueError as e:
                    raise ValueError(str(e))
                except TypeError as e:
                    raise TypeError(str(e))

            return True