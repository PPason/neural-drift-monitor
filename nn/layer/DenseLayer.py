import numpy as np
from nn.layer.Layer import Layer

class DenseLayer(Layer):
    def __init__(self, neurons_in_previous_layer, neurons_in_layer, activation_function, optimizer):
        super().__init__(neurons_in_previous_layer, neurons_in_layer, activation_function, optimizer)

    def forward(self, previous_a):
        self.previous_a = previous_a

        #print(f"previous a shape: {previous_a.shape}")
        #print(f"weights shape: {self.weights.shape}")
        #print(f"bias shape: {self.biases.shape}")

        self.z = previous_a @ self.weights + self.biases
        self.a = self.activation_function.value(self.z)

        return self.a

    def predict_forward(self, previous_a):
        z = previous_a @ self.weights + self.biases
        a = self.activation_function.value(z)

        return a

    def backward(self, previous_grad, batch_size):
        print(f"previous grad: {previous_grad.shape}")
        print(f"{self.activation_function.backward(self.z).shape}")
        print(f"weights shape: {self.weights.shape}")
        grad = previous_grad * self.activation_function.backward(self.z)
        print(f"grad shape {grad.shape}")
        grad_out = grad @ self.weights.T

        # grad out 400x8
        print(f"grad shape: {grad.shape}")
        print(f"previous a shape: {self.previous_a.shape}")
        self.weights_grad = (self.previous_a.T @ grad) / batch_size
        self.biases_grad = np.sum(grad, axis=0, keepdims=True) / batch_size

        return grad_out