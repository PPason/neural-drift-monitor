import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score
from strlearn.streams import StreamGenerator
from nn.MLP import MLP
from nn.activation.ReLU import ReLu
from nn.activation.Sigmoid import Sigmoid
from nn.initializer.He import He
from nn.initializer.Xavier import Xavier
from nn.loss.BinaryCrossEntropy import BinaryCrossEntropy
from nn.optimizer.AdaGrad import AdaGrad
from nn.optimizer.Adam import Adam
from nn.optimizer.GradientDescent import GradientDescent
from nn.optimizer.GradientDescentMomentum import GradientDescentMomentum
from nn.optimizer.RMSprop import RMSprop

n_chunks = 100

stream = StreamGenerator(n_chunks=n_chunks, chunk_size=500, n_drifts=2, concept_sigmoid_spacing=10, random_state=11)

mlp = MLP()

mlp.add_optimizer(RMSprop())
mlp.add_loss_function(BinaryCrossEntropy())

mlp.add_layer(100, ReLu(), He())
mlp.add_layer(100, ReLu(), He())
mlp.add_layer(1, Sigmoid(), Xavier())

accuracies = []

first = True

for n_chunk in range(n_chunks):
    X_chunk, y_chunk = stream.get_chunk()

    if first:
        mlp.partial_fit(X_chunk, y_chunk)
        first = False
        continue

    predictions = mlp.predict(X_chunk)

    accuracies.append(accuracy_score(y_chunk, predictions))

    mlp.partial_fit(X_chunk, y_chunk)

errors = mlp.errors

fig, ax = plt.subplots(nrows=1, ncols=2)

ax[0].plot(np.arange(1,n_chunks), accuracies)
ax[1].plot(np.arange(n_chunks), errors)

plt.show()