import numpy as np
from nn.layer.Layer import Layer

class SigmoidLayer(Layer):
    def __init__(self, neurons_in_previous_layer, neurons_in_layer, activation_function, input_date_rows_amount):
        super().__init__(neurons_in_previous_layer, neurons_in_layer, activation_function, input_date_rows_amount)

    def forward(self, z):
        self.z = z
        self.forward_cache = self.activation_function.value(self.weights @ z + self.biases)
        return self.forward_cache

    def backward(self, grad_from_previous_layer):
        delta = self.forward_cache - 1 # change to y
        grad = self.weights.T @ delta

        self.weights_grad = (grad @ self.z.T) / self.m
        self.biases_grad = np.sum(grad, axis=1, keepdims=True) / self.m

        return grad