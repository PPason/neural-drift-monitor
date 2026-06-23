import copy
import numpy as np
from strlearn.streams import StreamGenerator
from Monitor.Monitor import Monitor
from Visualizer.metrics.PerNetMetricsChart import PerNetMetricsChart
from nn.MLP import MLP
from nn.activation.ReLu import ReLu
from nn.activation.Sigmoid import Sigmoid
from nn.initializer.He import He
from nn.initializer.Xavier import Xavier
from nn.loss.BinaryCrossEntropy import BinaryCrossEntropy
from nn.optimizer.Adam import Adam

def create_mlp():
    mlp = MLP(batch_size=200)

    mlp.add_optimizer(Adam())
    mlp.add_loss_function(BinaryCrossEntropy())

    mlp.add_layer(100, ReLu(), He())
    mlp.add_layer(1, Sigmoid(), Xavier())

    return mlp

def create_monitor(cut_first_n_chunks=None):
    delta_t = 1

    charts = [PerNetMetricsChart(cut_first_n_chunks=cut_first_n_chunks)]

    animations = []

    return Monitor(charts, animations, delta_t=delta_t)

n_chunks = 1000
chunk_size = 500

cut_first_n_chunks = 100

amount_per_type = 100
drift_types = ["none", "abrupt", "gradual"]

metrics_names = ["velocity", "acceleration", "ema_velocity"]

# 3 x 3 x 100
results = np.zeros((len(drift_types), len(metrics_names), amount_per_type))

for i, drift_type in enumerate(drift_types):

    for j in range(amount_per_type):

        stream = None

        match drift_type:
            case "none":
                stream = StreamGenerator(n_chunks=n_chunks, chunk_size=chunk_size, n_drifts=0)
            case "abrupt":
                stream = StreamGenerator(n_chunks=n_chunks, chunk_size=chunk_size, n_drifts=1)
            case "gradual":
                stream = StreamGenerator(n_chunks=n_chunks, chunk_size=chunk_size, n_drifts=1, concept_sigmoid_spacing=5)

        first = True

        monitor = create_monitor()

        mlp = create_mlp()

        for n_chunk in range(n_chunks):
            X_chunk, y_chunk = stream.get_chunk()

            if first:
                mlp.partial_fit(X_chunk, y_chunk)
                first = False
                monitor.add_weights(mlp.weights.copy())
                continue

            predictions = mlp.predict(X_chunk)

            mlp.partial_fit(X_chunk, y_chunk)
            monitor.add_weights(copy.deepcopy(mlp.weights))

        for k, metric_name in enumerate(metrics_names):
            results[i, k, j] = np.max(monitor.analyzers[0].get_metrics()[metric_name][cut_first_n_chunks:])

for i, metric_name in enumerate(metrics_names):
    print(f"{metric_name}\n")

    for j, drift_type in enumerate(drift_types):
        print(f"{drift_type}: {results[j, i, :]}")