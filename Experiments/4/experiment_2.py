import copy
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
from strlearn.streams import StreamGenerator
from Monitor.Monitor import Monitor
from nn.MLP import MLP
from nn.activation.Linear import Linear
from nn.activation.ReLU import ReLU
from nn.activation.Sigmoid import Sigmoid
from nn.initializer.He import He
from nn.initializer.Xavier import Xavier
from nn.loss.BinaryCrossEntropy import BinaryCrossEntropy
from nn.loss.SoftmaxCrossEntropy import SoftmaxCrossEntropy
from nn.optimizer.GradientDescent import GradientDescent

def create_mlp(random_state):
    mlp = MLP(batch_size=200, random_state=random_state)

    mlp.add_optimizer(GradientDescent())
    mlp.add_loss_function(SoftmaxCrossEntropy())

    mlp.add_layer(100, ReLU(), He())
    mlp.add_layer(2, Linear(), Xavier())

    return mlp

def create_monitor(delta_t=1):
    return Monitor([], [], delta_t=delta_t)

def tsne(weights):
    tsne = TSNE(n_components=2)
    return tsne.fit_transform(weights)

n_chunks = 1000

n_drifts = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
drift_types = ["abrupt", "gradual", "incremental"]

for drift_type in drift_types:

    for drift in n_drifts:

        fig, ax = plt.subplots(3, 1, figsize=(15, 15))

        mlp = create_mlp(random_state=124124124459971)
        monitor = create_monitor()

        stream = None

        match drift_type:
            case "abrupt":
                stream = StreamGenerator(n_chunks=n_chunks, chunk_size=200, n_drifts=drift, concept_sigmoid_spacing=999)
            case "gradual":
                stream = StreamGenerator(n_chunks=n_chunks, chunk_size=200, n_drifts=drift, concept_sigmoid_spacing=5)
            case "incremental":
                stream = StreamGenerator(n_chunks=n_chunks, chunk_size=200, n_drifts=drift, concept_sigmoid_spacing=5, incremental=True)

        for n_chunk in range(n_chunks):
            X_chunk, y_chunk = stream.get_chunk()

            mlp.partial_fit(X_chunk, y_chunk, [0, 1])
            monitor.add_weights(copy.deepcopy(mlp.weights))

        weights_net = monitor.weights_history.history_normalized_net
        diff_net = np.diff(weights_net, axis=0)

        weights_layers = monitor.weights_history.history_layers
        weights_layer0 = weights_layers[0]
        weights_layer1 = weights_layers[1]

        diff_layer0 = np.diff(weights_layer0, axis=0)
        diff_layer1 = np.diff(weights_layer1, axis=0)

        diff_net_tsne = tsne(diff_net)

        diff_layer0_tsne = tsne(diff_layer0)
        diff_layer1_tsne = tsne(diff_layer1)

        fig.suptitle(f"{drift_type} | drifts: {drift}")

        ax[0].scatter(diff_layer0_tsne[:, 0], diff_layer0_tsne[:, 1], c=range(len(diff_layer0_tsne)), cmap="viridis", s=30)
        ax[1].scatter(diff_layer1_tsne[:, 0], diff_layer1_tsne[:, 1], c=range(len(diff_layer1_tsne)), cmap="viridis", s=30)
        ax[2].scatter(diff_net_tsne[:, 0], diff_net_tsne[:, 1], c=range(len(diff_net_tsne)), cmap="viridis", s=30)

        ax[0].plot(diff_layer0_tsne[:, 0], diff_layer0_tsne[:, 1], alpha=0.1)
        ax[1].plot(diff_layer1_tsne[:, 0], diff_layer1_tsne[:, 1], alpha=0.1)
        ax[2].plot(diff_net_tsne[:, 0], diff_net_tsne[:, 1], alpha=0.1)

        ax[0].set_title("Layer 1")
        ax[1].set_title("Layer 2")
        ax[2].set_title("Full net")

        fig.savefig(f"results_2_2/{drift_type}_{drift}.png")

# no drift

fig, ax = plt.subplots(3, 1, figsize=(15, 15))

mlp = create_mlp(random_state=124124124459971)
monitor = create_monitor()

stream = StreamGenerator(n_chunks=n_chunks, chunk_size=200, n_drifts=0, concept_sigmoid_spacing=999)

for n_chunk in range(n_chunks):
    X_chunk, y_chunk = stream.get_chunk()

    mlp.partial_fit(X_chunk, y_chunk, [0, 1])
    monitor.add_weights(copy.deepcopy(mlp.weights))

weights_net = monitor.weights_history.history_normalized_net
diff_net = np.diff(weights_net, axis=0)

weights_layers = monitor.weights_history.history_layers
weights_layer0 = weights_layers[0]
weights_layer1 = weights_layers[1]

diff_layer0 = np.diff(weights_layer0, axis=0)
diff_layer1 = np.diff(weights_layer1, axis=0)

diff_net_tsne = tsne(diff_net)

diff_layer0_tsne = tsne(diff_layer0)
diff_layer1_tsne = tsne(diff_layer1)

fig.suptitle(f"None | drifts: 0")

ax[0].scatter(diff_layer0_tsne[:, 0], diff_layer0_tsne[:, 1], c=range(len(diff_layer0_tsne)), cmap="viridis", s=30)
ax[1].scatter(diff_layer1_tsne[:, 0], diff_layer1_tsne[:, 1], c=range(len(diff_layer1_tsne)), cmap="viridis", s=30)
ax[2].scatter(diff_net_tsne[:, 0], diff_net_tsne[:, 1], c=range(len(diff_net_tsne)), cmap="viridis", s=30)

ax[0].plot(diff_layer0_tsne[:, 0], diff_layer0_tsne[:, 1], alpha=0.1)
ax[1].plot(diff_layer1_tsne[:, 0], diff_layer1_tsne[:, 1], alpha=0.1)
ax[2].plot(diff_net_tsne[:, 0], diff_net_tsne[:, 1], alpha=0.1)

ax[0].set_title("Layer 1")
ax[1].set_title("Layer 2")
ax[2].set_title("Full net")

fig.savefig(f"results_2_2/none_0.png")