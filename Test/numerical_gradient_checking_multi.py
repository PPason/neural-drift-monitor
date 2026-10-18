import numpy as np
from sklearn.datasets import make_classification, make_moons
from nn.MLP import MLP
from nn.activation.LeakyReLU import LeakyReLU
from nn.activation.Linear import Linear
from nn.activation.ReLU import ReLU
from nn.activation.Sigmoid import Sigmoid
from nn.activation.Softplus import Softplus
from nn.activation.Tanh import Tanh
from nn.initializer.He import He
from nn.initializer.Xavier import Xavier
from nn.loss.SoftmaxCrossEntropy import SoftmaxCrossEntropy
from nn.optimizer.Adam import Adam
from nn.regularization.Empty import Empty
from nn.regularization.Lasso import Lasso
from nn.regularization.Ridge import Ridge

random_state = 11
n_times = 100

activations = [ReLU(), LeakyReLU(), Sigmoid(), Tanh(), Softplus()]
regs = [Lasso(), Ridge(), Empty()]

results = np.zeros((n_times, len(activations), len(regs), 2, 2))

for n_a, activation in enumerate(activations):

    for n_r, reg in enumerate(regs):

        for n_time in range(n_times):
            seed = random_state + n_time

            mlp = MLP(batch_size=100, random_state=seed)
            mlp.add_optimizer(Adam())
            mlp.add_loss_function(SoftmaxCrossEntropy())
            mlp.add_regularization(reg)

            if n_a == 1 or n_a == 0:
                mlp.add_layer(30, activation, He())
            else:
                mlp.add_layer(30, activation, Xavier())

            mlp.add_layer(5, Linear(), Xavier())

            mlp.n_classes = 5

            X, y = make_classification(n_samples=100, n_classes=5, n_features=30, n_informative=10, random_state=seed)

            y = mlp._one_hot_encoding(y)

            mlp._initialize_layers(X)

            y_pred = mlp._forward(X)

            # loss = mlp.loss_fn.value(y, y_pred)

            grad = mlp.loss_fn.backward(y, y_pred)

            mlp._backward(grad)

            for layer in mlp.layers:
                layer.optimizer.apply_regularization(mlp.regularization, layer)

            epsilon = 1e-6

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
                        for l in mlp.layers:
                            loss_plus_epsilon += mlp.regularization.value(l.weights)

                        layer.weights[width][height] = original_param

                        layer.weights[width][height] -= epsilon

                        y_pred = mlp._forward(X)

                        loss_minus_epsilon = mlp.loss_fn.value(y, y_pred)
                        for l in mlp.layers:
                            loss_minus_epsilon += mlp.regularization.value(l.weights)

                        layer.weights[width][height] = original_param

                        numerical_grad[width, height] = (loss_plus_epsilon - loss_minus_epsilon)/(2*epsilon)

                # print(f"weights, layer {i}: {np.linalg.norm(w_grad - numerical_grad)/(np.linalg.norm(w_grad) + np.linalg.norm(numerical_grad))}")
                # print(f"weights, layer {i}: {np.linalg.norm(w_grad - numerical_grad) / (np.max([np.abs(np.linalg.norm(w_grad)), np.abs(np.linalg.norm(numerical_grad))]))}")
                results[n_time, n_a, n_r, i, 0] = np.linalg.norm(w_grad - numerical_grad) / (
                    np.max([np.abs(np.linalg.norm(w_grad)), np.abs(np.linalg.norm(numerical_grad))]))

                b_grad = layer.biases_grad

                b = layer.biases

                numerical_grad = np.zeros(shape=b_grad.shape)

                for width in range(b.shape[0]):
                    for height in range(b.shape[1]):
                        original_param = layer.biases[width][height]

                        layer.biases[width][height] += epsilon

                        y_pred = mlp._forward(X)

                        loss_plus_epsilon = mlp.loss_fn.value(y, y_pred)
                        for l in mlp.layers:
                            loss_plus_epsilon += mlp.regularization.value(l.weights)

                        layer.biases[width][height] = original_param

                        layer.biases[width][height] -= epsilon

                        y_pred = mlp._forward(X)

                        loss_minus_epsilon = mlp.loss_fn.value(y, y_pred)
                        for l in mlp.layers:
                            loss_minus_epsilon += mlp.regularization.value(l.weights)

                        layer.biases[width][height] = original_param

                        numerical_grad[width, height] = (loss_plus_epsilon - loss_minus_epsilon) / (2 * epsilon)

                    # print(f"biases, layer {i}: {np.linalg.norm(b_grad - numerical_grad) / (np.linalg.norm(b_grad) + np.linalg.norm(numerical_grad))}")
                    # print(f"biases, layer {i}: {np.linalg.norm(b_grad - numerical_grad) / (np.max([np.abs(np.linalg.norm(b_grad)), np.abs(np.linalg.norm(numerical_grad))]))}")
                    results[n_time, n_a, n_r, i, 1] = np.linalg.norm(b_grad - numerical_grad) / (
                        np.max([np.abs(np.linalg.norm(b_grad)), np.abs(np.linalg.norm(numerical_grad))]))

np.save("grad_check_multi.npy", results)