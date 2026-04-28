import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score
from strlearn.streams import StreamGenerator

from WeightsAnalyzer.analyzer.Analyzer import Analyzer
from nn.MLP import MLP
from nn.activation.ReLu import ReLu
from nn.activation.Sigmoid import Sigmoid
from nn.initializer.He import He
from nn.initializer.Xavier import Xavier
from nn.loss.BinaryCrossEntropy import BinaryCrossEntropy
from nn.loss.MSE import MSE
from nn.optimizer.AdaGrad import AdaGrad
from nn.optimizer.Adam import Adam
from nn.optimizer.GradientDescent import GradientDescent
from nn.optimizer.GradientDescentMomentum import GradientDescentMomentum
from nn.optimizer.RMSprop import RMSprop

from sklearn.decomposition import PCA

from nn.regularization.Lasso import Lasso
from nn.regularization.Ridge import Ridge

n_chunks = 500

stream = StreamGenerator(n_chunks=n_chunks, chunk_size=300, n_drifts=1, random_state=13)

mlp = MLP()

mlp.add_optimizer(Adam())
mlp.add_loss_function(MSE())
mlp.add_regularization(Ridge())

mlp.add_layer(32, ReLu(), He())
mlp.add_layer(16, ReLu(), He())
mlp.add_layer(8, ReLu(), He())
mlp.add_layer(4, ReLu(), He())
mlp.add_layer(1, Sigmoid(), Xavier())

accuracies = []

first = True

analyzer = Analyzer(5)

for n_chunk in range(n_chunks):
    X_chunk, y_chunk = stream.get_chunk()

    if first:
        mlp.partial_fit(X_chunk, y_chunk)
        first = False
        continue

    predictions = mlp.predict(X_chunk)

    analyzer.analyze(mlp.weights)

    accuracies.append(accuracy_score(y_chunk, predictions))

    mlp.partial_fit(X_chunk, y_chunk)

errors = mlp.errors
velocities = analyzer.get_velocities()
accelerations = analyzer.get_accelerations()

fig, ax = plt.subplots(nrows=1, ncols=2)
fig1, ax1 = plt.subplots(nrows=5, ncols=2)

ax[0].plot(np.arange(1,n_chunks), accuracies)
ax[1].plot(np.arange(n_chunks), errors)

for i in range(5):
    ax1[i][0].plot(np.arange(n_chunks - 1), velocities[i, :])
    ax1[i][1].plot(np.arange(n_chunks - 1), accelerations[i, :])

    ax1[i][0].set_ylim([np.min(velocities[i, :]), np.max(velocities[i, 2:])])
    ax1[i][1].set_ylim([np.min(accelerations[i, :]), np.max(accelerations[i, 2:])])

plt.show()