import numpy as np
from matplotlib import pyplot as plt
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier
from strlearn.streams import StreamGenerator

from nn.MLP import MLP
from nn.activation.Linear import Linear
from nn.activation.ReLU import ReLU
from nn.activation.Sigmoid import Sigmoid
from nn.initializer.He import He
from nn.initializer.Xavier import Xavier
from nn.loss.BinaryCrossEntropy import BinaryCrossEntropy
from nn.loss.SoftmaxCrossEntropy import SoftmaxCrossEntropy
from nn.optimizer.Adam import Adam

def get_player1():
    player1 = MLP(batch_size=200)

    player1.add_optimizer(Adam())
    player1.add_loss_function(SoftmaxCrossEntropy())

    player1.add_layer(100, ReLU(), He())
    player1.add_layer(3, Linear(), Xavier())

    return player1

def get_player2():
    player2 = MLPClassifier(nesterovs_momentum=False, solver='adam', batch_size=200, alpha=0, hidden_layer_sizes=(100,),
                            learning_rate_init=0.001)

    return player2

amount = 9

n_chunks = 500

accuracies = np.zeros((2, amount, n_chunks))

for i in range(amount):

    stream = StreamGenerator(n_chunks=n_chunks, chunk_size=200, n_drifts=3, concept_sigmoid_spacing=5, incremental=True, n_classes=3, n_clusters_per_class=1)

    first = True

    player1 = get_player1()
    player2 = get_player2()

    for n_chunk in range(n_chunks):
        X_chunk, y_chunk = stream.get_chunk()

        if first:
            player1.partial_fit(X_chunk, y_chunk, classes=[0, 1, 2])
            player2.partial_fit(X_chunk, y_chunk, classes=[0, 1, 2])
            first = False
            continue

        predictions_player1 = player1.predict(X_chunk)
        predictions_player2 = player2.predict(X_chunk)

        player1.partial_fit(X_chunk, y_chunk)
        player2.partial_fit(X_chunk, y_chunk)

        accuracies[0, i, n_chunk] = accuracy_score(y_chunk, predictions_player1)
        accuracies[1, i, n_chunk] = accuracy_score(y_chunk, predictions_player2)

rows = 3
cols = 3

round = 0

fig , ax = plt.subplots(nrows=rows, ncols=cols, figsize=(10, 10))

for row in range(rows):
    for col in range(cols):
        ax[row, col].plot(accuracies[0, round, :], label="Mój")
        ax[row, col].plot(accuracies[1, round, :], label="Sci-kit")
        ax[row, col].legend()

        round += 1

plt.show()

save = False

if save:
    fig.savefig("round4.png")