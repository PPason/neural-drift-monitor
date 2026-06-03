import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, confusion_matrix

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from nn.activation.Linear import Linear
from nn.debug.LayerInfo import LayerInfo
from nn.MLP import MLP
from nn.activation.ReLu import ReLu
from nn.activation.Tanh import Tanh
from nn.initializer.He import He
from nn.initializer.Xavier import Xavier
from nn.loss.MSE import MSE
from nn.loss.SoftmaxCrossEntropy import SoftmaxCrossEntropy
from nn.optimizer.Adam import Adam
from nn.optimizer.GradientDescent import GradientDescent
from nn.regularization.Lasso import Lasso
from nn.regularization.Ridge import Ridge

random_state = 8

data = load_iris()

X = data.data

X = (X - np.mean(X, axis=0))/np.std(X, axis=0)

y = data.target

n_classes = np.unique(y).shape[0]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=random_state)

n_epochs = 25

mlp = MLP(n_epochs= n_epochs, n_classes=n_classes, batch_size=8)

mlp.add_optimizer(Adam(learning_rate=0.001))
mlp.add_loss_function(SoftmaxCrossEntropy())
mlp.add_regularization(Ridge(l=0.001))

mlp.add_layer(100, ReLu(), He())
mlp.add_layer(n_classes, Linear(), Xavier())

predictions = mlp.fit(X_train, y_train).predict(X_test)

print(accuracy_score(y_test, predictions))

print(confusion_matrix(y_test, predictions))

errors = mlp.errors

fig, ax = plt.subplots()
ax.plot(np.arange(n_epochs), errors)

fig1, ax1 = plt.subplots(nrows=1, ncols=2)
ax1[0].scatter(X_test[:, 0], X_test[:, 1], c=y_test)
ax1[1].scatter(X_test[:, 0], X_test[:, 1], c=predictions)

plt.show()