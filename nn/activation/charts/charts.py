import numpy as np
from matplotlib import pyplot as plt

def relu(z):
    return np.maximum(0, z)

def relu_derivative(z):
    return np.where(z > 0, 1, 0)

def leaky_relu(z, alpha=0.01):
    return np.where(z > 0, z, alpha*z)

def leaky_relu_derivative(z, alpha=0.01):
    return np.where(z > 0, 1, alpha)

def sigmoid(z):
    return 1/(1+np.exp(-z))

def sigmoid_derivative(z):
    return sigmoid(z) * (1 - sigmoid(z))

activations = [relu, leaky_relu, sigmoid]
activations_derivatives = [relu_derivative, leaky_relu_derivative, sigmoid_derivative]
names = ["ReLU", "LeakyReLU", "Sigmoid"]

range = np.linspace(-5,5,1000)

for i, (activation, activation_derivative) in enumerate(zip(activations, activations_derivatives)):
    values = activation(range)
    derivatives = activation_derivative(range)

    fig, ax = plt.subplots()

    ax.plot(range, values, label=f"{names[i]}")
    ax.plot(range, derivatives, label=f"pochodna {names[i]}")
    ax.legend()

    fig.savefig(fname=f"{names[i]}")