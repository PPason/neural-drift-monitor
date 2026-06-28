import copy
import numpy as np
from strlearn.streams import StreamGenerator
from Monitor.Monitor import Monitor
from Visualizer.metrics.PerNetMetricsChart import PerNetMetricsChart
from nn.MLP import MLP
from nn.activation.ReLU import ReLU
from nn.activation.Sigmoid import Sigmoid
from nn.initializer.He import He
from nn.initializer.Xavier import Xavier
from nn.loss.BinaryCrossEntropy import BinaryCrossEntropy
from nn.optimizer.Adam import Adam

def create_mlp(random_state):
    mlp = MLP(batch_size=200, random_state=random_state)

    mlp.add_optimizer(Adam())
    mlp.add_loss_function(BinaryCrossEntropy())

    mlp.add_layer(100, ReLU(), He())
    mlp.add_layer(100, ReLU(), He())
    mlp.add_layer(1, Sigmoid(), Xavier())

    return mlp

def create_monitor(cut_first_n_chunks=None, delta_t=1):
    charts = [PerNetMetricsChart(cut_first_n_chunks=cut_first_n_chunks)]

    animations = []

    return Monitor(charts, animations, delta_t=delta_t)

random_state_mlp = 11

n_chunks = 400
chunk_size = 200

warmup = 75

delta_t = 1

amount_per_type = 100
drift_types = ["none", "abrupt", "gradual"]

stats_types = ["mean", "max"]

metrics_names = ["velocity", "acceleration", "ema_velocity"]

# 3 x 3 x 2 x 100
results = np.zeros((len(drift_types), len(metrics_names), len(stats_types), amount_per_type))

# 3 x 100
results_path_lengths = np.zeros((len(drift_types), amount_per_type))

for i, drift_type in enumerate(drift_types):

    for j in range(amount_per_type):

        stream = None

        match drift_type:
            case "none":
                stream = StreamGenerator(n_chunks=n_chunks, chunk_size=chunk_size, n_drifts=0)
            case "abrupt":
                stream = StreamGenerator(n_chunks=n_chunks, chunk_size=chunk_size, n_drifts=1, concept_sigmoid_spacing=999)
            case "gradual":
                stream = StreamGenerator(n_chunks=n_chunks, chunk_size=chunk_size, n_drifts=1, concept_sigmoid_spacing=5)

        monitor = create_monitor(delta_t=delta_t)

        mlp = create_mlp(random_state=random_state_mlp)

        for n_chunk in range(n_chunks):
            X_chunk, y_chunk = stream.get_chunk()

            mlp.partial_fit(X_chunk, y_chunk, classes=[0,1])
            monitor.add_weights(copy.deepcopy(mlp.weights))

        path_length = False

        for k, metric_name in enumerate(metrics_names):
            metric = monitor.analyzers[0].get_metrics()[metric_name][delta_t+1+warmup:]

            if metric_name == "velocity" and not path_length:
                results_path_lengths[i, j] = np.sum(metric)

                path_length = True

            for l, stat_type in enumerate(stats_types):

                match stat_type:
                    case "mean":
                        results[i, k, l, j] = np.mean(metric)
                    case "max":
                        results[i, k, l, j] = np.max(metric)

save = True

if save:
    np.save("results.npy", results)
    np.save("results_pl.npy", results_path_lengths)