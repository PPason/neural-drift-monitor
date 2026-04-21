import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles, make_moons
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from debug.LayerInfo import LayerInfo
from nn.MLP import MLP
from nn.activation.ReLu import ReLu
from nn.activation.Sigmoid import Sigmoid
from nn.activation.Softplus import Softplus
from nn.activation.Tanh import Tanh
from nn.activation.LeakyReLu import LeakyReLu
from nn.initializer.He import He
from nn.initializer.Xavier import Xavier
from nn.loss.BinaryCrossEntropy import BinaryCrossEntropy
from nn.loss.HuberLoss import HuberLoss
from nn.loss.MAE import MAE
from nn.loss.MSE import MSE
from nn.optimizer.Adam import Adam
from nn.optimizer.GradientDescent import GradientDescent

from matplotlib.animation import FuncAnimation

from nn.optimizer.GradientDescentMomentum import GradientDescentMomentum

random_state = 7

X, y = make_moons(n_samples=5000,
                    noise=0.1,
                    random_state=random_state)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=random_state)

n_epochs = 500

mlp = MLP(n_epochs)

mlp.add_optimizer(Adam(0.01, 0.9, 0.999))
mlp.add_loss_function(BinaryCrossEntropy())

mlp.add_layer(128, Tanh(), Xavier())
mlp.add_layer(64, Tanh(), Xavier())
mlp.add_layer(1, Sigmoid(), Xavier())

n_samples_in_batch = 30

predictions = []

for i in range(int(X_train.shape[0]/n_samples_in_batch)):
    X_batch = X_train[i*n_samples_in_batch:(i+1)*n_samples_in_batch]
    y_batch = y_train[i*n_samples_in_batch:(i+1)*n_samples_in_batch]

    if i != 0:
        predict = mlp.predict(X_test)
        predictions.append(predict)

    mlp.partial_fit(X_batch, y_batch)

errors = mlp.errors

fig1, ax1 = plt.subplots(nrows=1, ncols=3)
ax1[0].scatter(X_test[:, 0], X_test[:, 1], c=y_test)
scat = ax1[1].scatter(X_test[:, 0], X_test[:, 1], c=predictions[0])
line, = ax1[2].plot(np.arange(int(X_train.shape[0]/n_samples_in_batch)), errors)

def update(frame):
    new_colors = predictions[frame].flatten()
    scat.set_array(new_colors)
    return scat,

def update1(frame):
    x = np.arange(frame)
    y = errors[:frame]
    line.set_data(x, y)
    return line,

animation = FuncAnimation(fig1, update, frames=len(predictions), interval=50, blit=True)

animation1 = FuncAnimation(fig1, update1, frames=len(errors), interval=50, blit=True)

plt.show()