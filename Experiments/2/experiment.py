import copy
import numpy as np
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

def create_mlp(random_state, optimizer):
    mlp = MLP(batch_size=200, random_state=random_state)

    match optimizer:
        case "adam":
            mlp.add_optimizer(Adam())
        case "gd":
            mlp.add_optimizer(GradientDescent(learning_rate=0.01))
        case "gdm":
            mlp.add_optimizer(GradientDescentMomentum(learning_rate=0.01, momentum_coefficient=0.9))

    mlp.add_loss_function(SoftmaxCrossEntropy())

    mlp.add_layer(100, ReLU(), He())
    mlp.add_layer(2, Linear(), Xavier())

    return mlp

def create_monitor(delta_t=1):
    return Monitor([], [], delta_t=delta_t)

random_state_mlp = 11

n_chunks = 400
chunk_size = 200

warmup = 100

delta_t = 1

amount_per_type = 100
drift_types = ["none", "abrupt", "gradual", "incremental"]

stats_types = ["mean", "max", "path_length", "95percentile"]

optimizers = ["adam", "gdm", "gd"]

# 4 x 3 x 5 x 100
results = np.zeros((len(drift_types), len(optimizers), len(stats_types), amount_per_type))

for i, drift_type in enumerate(drift_types):

    for o, optimizer in enumerate(optimizers):

        for j in range(amount_per_type):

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

                mlp.partial_fit(X_chunk, y_chunk, classes=[0,1])
                monitor.add_weights(copy.deepcopy(mlp.weights))

            velocity = monitor.analyzers[0].get_metrics()["velocity"][delta_t+1+warmup:]

            for l, stat_type in enumerate(stats_types):

                match stat_type:
                    case "mean":
                        results[i, o, l, j] = np.mean(velocity)
                    case "max":
                        results[i, o, l, j] = np.max(velocity)
                    case "path_length":
                        path_length = np.sum(velocity)
                        results[i, o, l, j] = path_length
                    case "95percentile":
                        percentile = np.percentile(velocity, 95)
                        results[i, o, l, j] = percentile

save = False

if save:
    np.save("results2.npy", results)