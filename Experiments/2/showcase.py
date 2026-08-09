import copy
import numpy as np
from matplotlib import pyplot as plt
from strlearn.streams import StreamGenerator
from Monitor.Monitor import Monitor
from nn.MLP import MLP
from nn.activation.ReLU import ReLU
from nn.activation.Sigmoid import Sigmoid
from nn.initializer.He import He
from nn.initializer.Xavier import Xavier
from nn.loss.BinaryCrossEntropy import BinaryCrossEntropy
from nn.optimizer.Adam import Adam
from nn.optimizer.GradientDescent import GradientDescent
from nn.optimizer.GradientDescentMomentum import GradientDescentMomentum

def create_mlp(random_state, optimizer):
    mlp = MLP(batch_size=200, random_state=random_state)

    match optimizer:
        case "adam":
            mlp.add_optimizer(Adam())
        case "gd":
            mlp.add_optimizer(GradientDescent(learning_rate=0.01))
        case "gdm":
            mlp.add_optimizer(GradientDescentMomentum(learning_rate=0.01, momentum_coefficient=0.9))

    mlp.add_loss_function(BinaryCrossEntropy())

    mlp.add_layer(100, ReLU(), He())
    mlp.add_layer(1, Sigmoid(), Xavier())

    return mlp

def create_monitor(delta_t=1):
    return Monitor([], [], delta_t=delta_t)

random_state_mlp = 11

n_chunks = 400
chunk_size = 200

delta_t = 1

optimizers = ["adam", "gdm", "gd"]

drift_types = ["none", "abrupt", "gradual", "incremental"]

figs = []

for o, optimizer in enumerate(optimizers):

    fig, ax = plt.subplots(2,2, figsize=(15, 15))

    row = 0
    col = 0

    for i, drift_type in enumerate(drift_types):

        stream = None

        match drift_type:
            case "none":
                stream = StreamGenerator(n_chunks=n_chunks, chunk_size=chunk_size, n_drifts=0)
            case "abrupt":
                stream = StreamGenerator(n_chunks=n_chunks, chunk_size=chunk_size, n_drifts=1, concept_sigmoid_spacing=999)
            case "gradual":
                stream = StreamGenerator(n_chunks=n_chunks, chunk_size=chunk_size, n_drifts=1, concept_sigmoid_spacing=5)
            case "incremental":
                stream = StreamGenerator(n_chunks=n_chunks, chunk_size=chunk_size, n_drifts=1, concept_sigmoid_spacing=5, incremental=True)

        monitor = create_monitor(delta_t=delta_t)

        mlp = create_mlp(random_state=random_state_mlp, optimizer=optimizer)

        for n_chunk in range(n_chunks):
            X_chunk, y_chunk = stream.get_chunk()

            mlp.partial_fit(X_chunk, y_chunk, classes=[0, 1])
            monitor.add_weights(copy.deepcopy(mlp.weights))

        velocity = monitor.analyzers[0].get_metrics()["velocity"][delta_t+1:]

        ax[row, col].plot(np.arange(len(velocity)), velocity)
        ax[row, col].set_title(f"{optimizer} | {drift_type}")
        ax[row, col].set_xlabel("N chunk")
        ax[row, col].set_ylabel("Velocity")

        row += 1

        if row == 2:
            row = 0
            col = 1

    figs.append(fig)

save = False

if save:
    for fig, optimizer in zip(figs, optimizers):
        fig.savefig(f"{optimizer}.png")