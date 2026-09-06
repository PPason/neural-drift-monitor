import numpy as np
from sklearn.datasets import make_classification
from nn.MLP import MLP
from nn.activation.ReLU import ReLU
from nn.activation.Sigmoid import Sigmoid
from nn.initializer.He import He
from nn.initializer.Xavier import Xavier
from nn.loss.BinaryCrossEntropy import BinaryCrossEntropy
from nn.optimizer.Adam import Adam
from nn.regularization.Ridge import Ridge

mlp = MLP(batch_size=500)
mlp.add_optimizer(Adam())
mlp.add_loss_function(BinaryCrossEntropy())

mlp.add_layer(100, ReLU(), He())
mlp.add_layer(100, ReLU(), He())
mlp.add_layer(100, ReLU(), He())
mlp.add_layer(1, Sigmoid(), Xavier())

X, y = make_classification(n_samples=500)

y = y.reshape(-1, 1)

mlp._initialize_layers(X)

y_pred = mlp._forward(X)

loss = mlp.loss_fn.value(y, y_pred)

grad = mlp.loss_fn.backward(y, y_pred)

mlp._backward(grad)

for layer in mlp.layers:
    layer.optimizer.apply_regularization(mlp.regularization, layer)

epsilon = 0.000001

for i, layer in enumerate(mlp.layers):

    w_grad = layer.weights_grad

    w = layer.weights

    numerical_grad = np.zeros(shape=w_grad.shape)

    for width in range(w.shape[0]):
        for height in range(w.shape[1]):
            original_param = layer.weights[width][height]

            layer.weights[width][height] += epsilon

            y_pred = mlp._forward(X)
            loss_plus_epsilon = mlp.loss_fn.value(y, y_pred)

            layer.weights[width][height] = original_param

            layer.weights[width][height] -= epsilon

            y_pred = mlp._forward(X)
            loss_minus_epsilon = mlp.loss_fn.value(y, y_pred)

            layer.weights[width][height] = original_param

            numerical_grad[width, height] = (loss_plus_epsilon - loss_minus_epsilon)/(2*epsilon)

    print(f"weights, layer {i}: {np.linalg.norm(w_grad - numerical_grad)/(np.linalg.norm(w_grad) + np.linalg.norm(numerical_grad))}")

    b_grad = layer.biases_grad

    b = layer.biases

    numerical_grad = np.zeros(shape=b_grad.shape)

    for width in range(b.shape[0]):
        for height in range(b.shape[1]):
            original_param = layer.biases[width][height]

            layer.biases[width][height] += epsilon

            y_pred = mlp._forward(X)
            loss_plus_epsilon = mlp.loss_fn.value(y, y_pred)

            layer.biases[width][height] = original_param

            layer.biases[width][height] -= epsilon

            y_pred = mlp._forward(X)
            loss_minus_epsilon = mlp.loss_fn.value(y, y_pred)

            layer.biases[width][height] = original_param

            numerical_grad[width, height] = (loss_plus_epsilon - loss_minus_epsilon) / (2 * epsilon)

        print(f"biases, layer {i}: {np.linalg.norm(b_grad - numerical_grad) / (np.linalg.norm(b_grad) + np.linalg.norm(numerical_grad))}")