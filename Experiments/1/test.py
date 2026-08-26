import copy
from matplotlib import pyplot as plt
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

n_chunks = 200

stream_abrupt = StreamGenerator(n_chunks=n_chunks, chunk_size=200, n_drifts=1, concept_sigmoid_spacing=999)
stream_gradual = StreamGenerator(n_chunks=n_chunks, chunk_size=200, n_drifts=1, concept_sigmoid_spacing=5)
stream_incremental = StreamGenerator(n_chunks=n_chunks, chunk_size=200, n_drifts=1, concept_sigmoid_spacing=5, incremental=True)
stream_no_drift = StreamGenerator(n_chunks=n_chunks, chunk_size=200, n_drifts=0)

streams = [stream_abrupt, stream_gradual, stream_incremental, stream_no_drift]
streams_names = ["abrupt", "gradual", "incremental", "no_drift"]

random_state = 11

for i, stream in enumerate(streams):

    mlp = MLP(batch_size=200, random_state=random_state)

    mlp.add_optimizer(Adam())
    mlp.add_loss_function(BinaryCrossEntropy())

    mlp.add_layer(100, ReLU(), He())
    mlp.add_layer(100, ReLU(), He())
    mlp.add_layer(1, Sigmoid(), Xavier())

    delta_t = 1

    charts = [PerNetMetricsChart(save_chart=True, filename=streams_names[i])]

    animations = []

    monitor = Monitor(charts, animations, delta_t=delta_t)

    for n_chunk in range(n_chunks):
        X_chunk, y_chunk = stream.get_chunk()

        predictions = mlp.predict(X_chunk)

        mlp.partial_fit(X_chunk, y_chunk, classes=[0,1])
        monitor.add_weights(copy.deepcopy(mlp.weights))

    monitor.plot()

plt.show()