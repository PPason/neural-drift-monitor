import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score
from strlearn.streams import StreamGenerator

from WeightsAnalyzer.analyzer.Analyzer import Analyzer
from nn.MLP import MLP
from nn.activation.LeakyReLu import LeakyReLu
from nn.activation.Linear import Linear
from nn.activation.ReLu import ReLu
from nn.activation.Sigmoid import Sigmoid
from nn.initializer.He import He
from nn.initializer.Xavier import Xavier
from nn.loss.BinaryCrossEntropy import BinaryCrossEntropy
from nn.loss.MAE import MAE
from nn.loss.MSE import MSE
from nn.optimizer.AdaGrad import AdaGrad
from nn.optimizer.Adam import Adam
from nn.optimizer.GradientDescent import GradientDescent
from nn.optimizer.GradientDescentMomentum import GradientDescentMomentum
from nn.optimizer.RMSprop import RMSprop

from sklearn.decomposition import PCA

from nn.regularization.Lasso import Lasso
from nn.regularization.Ridge import Ridge

n_chunks = 1000

stream = StreamGenerator(n_chunks=n_chunks, chunk_size=500, n_drifts=1, random_state=654)

mlp = MLP()

mlp.add_optimizer(Adam(learning_rate=0.001))
mlp.add_loss_function(BinaryCrossEntropy())
#mlp.add_regularization(Lasso(l=0.001))

mlp.add_layer(64, LeakyReLu(), He())
mlp.add_layer(32, LeakyReLu(), He())
#mlp.add_layer(8, ReLu(), He())
mlp.add_layer(1, Sigmoid(), Xavier())

accuracies = []

first = True

n_layers = 3

analyzer = Analyzer(n_layers=n_layers)

for n_chunk in range(n_chunks):
    X_chunk, y_chunk = stream.get_chunk()

    if first:
        analyzer.ultra_precise_initial_analyze(mlp.initializer_layers_manually_and_get_weights(X_chunk))
        mlp.partial_fit(X_chunk, y_chunk)
        first = False
        analyzer.initial_analyze(mlp.weights)
        continue

    predictions = mlp.predict(X_chunk)

    accuracies.append(accuracy_score(y_chunk, predictions))

    mlp.partial_fit(X_chunk, y_chunk)

    analyzer.analyze(mlp.weights)

errors = mlp.errors
velocities = analyzer.get_velocities()
accelerations = analyzer.get_accelerations()
cosine_similarities = analyzer.get_cosine_similarities()
ema_velocities = analyzer.get_ema_velocities()

#print(f"velocities shape {velocities.shape}")
#print(f"accelerations shape {accelerations.shape}")
#print(f"cosine_similarities shape {cosine_similarities.shape}")
#print(f"ema_velocities shape {ema_velocities.shape}")

fig, ax = plt.subplots(nrows=1, ncols=1)
fig1, ax1 = plt.subplots(nrows=4, ncols=4)

#ax[0].plot(np.arange(1,n_chunks), accuracies)
ax.plot(np.arange(n_chunks), errors)
ax.set_title("Loss over n batch")
ax.set_xlabel("n batch")
ax.set_ylabel("loss")

for i in range(n_layers):
    # velocities
    ax1[i][0].plot(np.arange(n_chunks), velocities[i, :])
    ax1[i][0].set_ylim([np.min(velocities[i, :]), np.max(velocities[i, :])])

    # accelerations
    ax1[i][1].plot(np.arange(n_chunks), accelerations[i, :])
    ax1[i][1].set_ylim([np.min(accelerations[i, :]), np.max(accelerations[i, :])])

    # cos similarities
    ax1[i][2].plot(np.arange(n_chunks), cosine_similarities[i, :])
    ax1[i][2].set_ylim([np.min(cosine_similarities[i, :]), np.max(cosine_similarities[i, :])])

    # ema velocities
    ax1[i][3].plot(np.arange(n_chunks), ema_velocities[i, :])
    ax1[i][3].set_ylim([np.min(ema_velocities[i, :]), np.max(ema_velocities[i, :])])

plt.show()