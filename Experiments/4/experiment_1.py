import copy
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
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
from nn.optimizer.Adam import Adam
from nn.optimizer.GradientDescent import GradientDescent
from nn.optimizer.GradientDescentMomentum import GradientDescentMomentum

def create_mlp(optimizer, random_state=123123141):
    mlp = MLP(batch_size=200, random_state=random_state)

    match optimizer:
        case "adam":
            mlp.add_optimizer(Adam())
        case "gd":
            mlp.add_optimizer(GradientDescent())
        case "gdm":
            mlp.add_optimizer(GradientDescentMomentum())

    mlp.add_loss_function(SoftmaxCrossEntropy())

    mlp.add_layer(100, ReLU(), He())
    mlp.add_layer(2, Linear(), Xavier())

    return mlp

def create_monitor(delta_t=1):
    return Monitor([], [], delta_t=delta_t)

def pca(weights):
    pca = PCA(n_components=2)
    transformed = pca.fit_transform(weights)

    return transformed, pca.explained_variance_ratio_

n_chunks = 1000

n_drifts = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
optimizers = ["gd", "gdm", "adam"]

for optimizer in optimizers:

    for drift in n_drifts:

        fig, ax = plt.subplots(3, 1, figsize=(15, 15))

        mlp = create_mlp(optimizer=optimizer)
        monitor = create_monitor()

        stream = StreamGenerator(n_chunks=n_chunks, chunk_size=200, n_drifts=drift, concept_sigmoid_spacing=999)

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

        diff_net_pca, diff_net_pca_var = pca(diff_net)

        diff_layer0_pca, diff_layer0_pca_var = pca(diff_layer0)
        diff_layer1_pca, diff_layer1_pca_var = pca(diff_layer1)

        fig.suptitle(f"{optimizer} | drifts: {drift}")

        ax[0].scatter(diff_layer0_pca[:, 0], diff_layer0_pca[:, 1], c=range(len(diff_layer0_pca)), cmap="viridis", s=30)
        ax[1].scatter(diff_layer1_pca[:, 0], diff_layer1_pca[:, 1], c=range(len(diff_layer1_pca)), cmap="viridis", s=30)
        ax[2].scatter(diff_net_pca[:, 0], diff_net_pca[:, 1], c=range(len(diff_net_pca)), cmap="viridis", s=30)

        ax[0].set_xlabel(f"1st PCA component {diff_layer0_pca_var[0]:.3f}")
        ax[1].set_xlabel(f"1st PCA component {diff_layer1_pca_var[0]:.3f}")
        ax[2].set_xlabel(f"1st PCA component {diff_net_pca_var[0]:.3f}")

        ax[0].set_ylabel(f"2nd PCA component {diff_layer0_pca_var[1]:.3f}")
        ax[1].set_ylabel(f"2nd PCA component {diff_layer1_pca_var[1]:.3f}")
        ax[2].set_ylabel(f"2nd PCA component {diff_net_pca_var[1]:.3f}")

        ax[0].plot(diff_layer0_pca[:, 0], diff_layer0_pca[:, 1], alpha=0.1)
        ax[1].plot(diff_layer1_pca[:, 0], diff_layer1_pca[:, 1], alpha=0.1)
        ax[2].plot(diff_net_pca[:, 0], diff_net_pca[:, 1], alpha=0.1)

        ax[0].set_title("Layer 1")
        ax[1].set_title("Layer 2")
        ax[2].set_title("Full net")

        fig.savefig(f"results_1_1/{optimizer}_{drift}.png")