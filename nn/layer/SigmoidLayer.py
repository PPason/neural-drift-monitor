import numpy as np
from nn.layer.Layer import Layer

class SigmoidLayer(Layer):
    def __init__(self, neurons_in_previous_layer, neurons_in_layer, activation_function, optimizer):
        super().__init__(neurons_in_previous_layer, neurons_in_layer, activation_function, optimizer)

    def forward(self, z):
        self.z = z
        self.forward_cache = self.activation_function.value(self.weights @ z + self.biases)
        return self.forward_cache

    def backward(self, grad_from_previous_layer, batch_size):
        # grad_from_previous_layer = y
        delta = self.forward_cache - grad_from_previous_layer
        grad = self.weights.T @ delta

        self.weights_grad = (delta @ self.z.T) / batch_size
        self.biases_grad = np.sum(delta, axis=1, keepdims=True) / batch_size

        return grad