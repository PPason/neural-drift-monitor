import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from nn.MLP import MLP

random_state = 7

X, y = make_circles(n_samples=500,
                    noise=0.0,
                    factor=0.6,
                    random_state=random_state)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=random_state)

learning_rate = 0.1
threshold = 0.5
n_epochs = 200
optimizer_name = 'gd'
loss = 'binary cross entropy'
momentum_coefficient = 0.9

mlp = MLP(learning_rate, threshold, n_epochs, optimizer_name, loss, momentum_coefficient)

mlp.add_layer(128, 'relu', 'he')
mlp.add_layer(64, 'relu', 'he')
mlp.add_layer(32, 'relu', 'he')
mlp.add_layer(1, 'sigmoid', 'xavier')

predictions = mlp.fit(X_train, y_train).predict(X_test)

#print(predictions)

#print(accuracy_score(y_test, predictions))

#mlp.show_shapes()

errors = mlp.errors

fig, ax = plt.subplots()
ax.plot(np.arange(n_epochs), errors)

fig1, ax1 = plt.subplots(nrows=1, ncols=2)
ax1[0].scatter(X_test[:, 0], X_test[:, 1], c=y_test)
ax1[1].scatter(X_test[:, 0], X_test[:, 1], c=predictions)

plt.show()