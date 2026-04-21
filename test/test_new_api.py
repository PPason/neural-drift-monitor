import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from debug.LayerInfo import LayerInfo
from nn.MLP import MLP
from nn.activation.ReLu import ReLu
from nn.activation.Sigmoid import Sigmoid
from nn.activation.Softplus import Softplus
from nn.activation.Tanh import Tanh
from nn.initializer.He import He
from nn.initializer.Xavier import Xavier
from nn.loss.BinaryCrossEntropy import BinaryCrossEntropy
from nn.loss.HuberLoss import HuberLoss
from nn.loss.MAE import MAE
from nn.loss.MSE import MSE
from nn.optimizer.Adam import Adam
from nn.optimizer.GradientDescent import GradientDescent

random_state = 7

X, y = make_circles(n_samples=500,
                    noise=0.0,
                    factor=0.6,
                    random_state=random_state)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=random_state)

n_epochs = 300

mlp = MLP(n_epochs)

mlp.add_optimizer(Adam(0.001, 0.9, 0.999))
mlp.add_loss_function(MSE())

mlp.add_layer(16, ReLu(), He())
mlp.add_layer(8, ReLu(), He())
mlp.add_layer(1, Tanh(), Xavier())

layer_info = LayerInfo(mlp)

layer_info.show_layers_pre_fit()

predictions = mlp.fit(X_train, y_train).predict(X_test)

layer_info.show_layers_post_fit()
layer_info.show_weights_and_bias_shapes()
layer_info.show_weights_and_bias_grads_shapes()

errors = mlp.errors

fig, ax = plt.subplots()
ax.plot(np.arange(n_epochs), errors)

fig1, ax1 = plt.subplots(nrows=1, ncols=2)
ax1[0].scatter(X_test[:, 0], X_test[:, 1], c=y_test)
ax1[1].scatter(X_test[:, 0], X_test[:, 1], c=predictions)

plt.show()