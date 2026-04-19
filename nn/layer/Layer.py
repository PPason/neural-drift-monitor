from abc import abstractmethod

class Layer:
    def __init__(self, neurons_in_previous_layer, neurons_in_layer, activation_function, optimizer):
        self.neurons_in_previous_layer = neurons_in_previous_layer
        self.neurons_in_layer = neurons_in_layer
        self.activation_function = activation_function
        self.weights = None
        self.biases = None
        self.forward_cache = None
        self.weights_grad = None
        self.biases_grad = None
        self.z = None
        self.optimizer = optimizer

    @abstractmethod
    def forward(self, z):
        pass

    @abstractmethod
    def backward(self, grad_from_previous_layer, batch_size):
        pass

    def optimize(self):
        self.optimizer.optimize(self)