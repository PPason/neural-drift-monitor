import numpy as np
from nn.layer.Layer import Layer

class DenseLayer(Layer):
    def __init__(self, activation_function, optimizer ,regularization):
        super().__init__(activation_function, optimizer, regularization)
        self.name = 'DenseLayer'

    def forward(self, previous_a):
        self.previous_a = previous_a
        self.z = previous_a @ self.weights + self.biases
        self.a = self.activation_function.value(self.z)

        return self.a

    def predict_forward(self, previous_a):
        z = previous_a @ self.weights + self.biases
        a = self.activation_function.value(z)

        return a

    def backward(self, previous_grad, batch_size):
        grad = previous_grad * self.activation_function.backward(self.z)
        grad_out = grad @ self.weights.T

        self.weights_grad = (self.previous_a.T @ grad) / batch_size + self.regularization.backward(self.weights)
        self.biases_grad = np.sum(grad, axis=0, keepdims=True) / batch_size

        return grad_out