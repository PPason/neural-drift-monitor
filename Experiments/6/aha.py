import copy
import numpy as np
from matplotlib import pyplot as plt
from strlearn.streams import StreamGenerator
from Monitor.Monitor import Monitor
from Visualizer.direction_trajectory.PerLayerDirectionTrajectoryChart import PerLayerDirectionTrajectoryChart
from Visualizer.direction_trajectory.PerNetDirectionTrajectoryChart import PerNetDirectionTrajectoryChart
from Visualizer.kde.heatmap.PerLayerWeightsHeatmapChart import PerLayerWeightsHeatMapChart
from Visualizer.kde.heatmap.PerNetWeightsHeatmapChart import PerNetWeightsHeatMapChart
from Visualizer.metrics.PerLayerMetricsChart import PerLayerMetricsChart
from Visualizer.metrics.PerNetMetricsChart import PerNetMetricsChart
from Visualizer.trajectory.PerLayerTrajectoryChart import PerLayerTrajectoryChart
from Visualizer.trajectory.PerNetTrajectoryChart import PerNetTrajectoryChart
from nn.MLP import MLP
from nn.activation.Linear import Linear
from nn.activation.ReLU import ReLU
from nn.initializer.He import He
from nn.initializer.Xavier import Xavier
from nn.loss.SoftmaxCrossEntropy import SoftmaxCrossEntropy
from nn.optimizer.Adam import Adam

mlp = MLP(batch_size=200)
mlp.add_optimizer(Adam())
mlp.add_loss_function(SoftmaxCrossEntropy())

mlp.add_layer(100, ReLU(), He())
mlp.add_layer(2, Linear(), Xavier())

monitor = Monitor([PerNetMetricsChart(),
                   PerLayerMetricsChart(),
                   PerNetTrajectoryChart(),
                   PerLayerTrajectoryChart(),
                   PerNetDirectionTrajectoryChart(),
                   PerLayerDirectionTrajectoryChart(),
                   PerNetWeightsHeatMapChart(kernel_bandwidth=0.2),
                   PerLayerWeightsHeatMapChart(kernel_bandwidth=[0.2, 0.2])], [], 1)

n_chunks = 300

stream = StreamGenerator(n_chunks=n_chunks, chunk_size=200, n_drifts=1, concept_sigmoid_spacing=999)

epsilon = 0.000001

first = True

for n_chunk in range(n_chunks):
    X_chunk, y_chunk = stream.get_chunk()

    if first:
        mlp.n_classes = 2
        mlp._initialize_layers(X_chunk)
        first = False

    y_chunk = mlp._one_hot_encoding(y_chunk)

    for i, layer in enumerate(mlp.layers):
        w = layer.weights

        numerical_grad = np.zeros(shape=w.shape)

        for width in range(w.shape[0]):
            for height in range(w.shape[1]):
                original_param = layer.weights[width][height]

                layer.weights[width][height] += epsilon

                y_pred = mlp._forward(X_chunk)

                loss_plus_epsilon = mlp.loss_fn.value(y_chunk, y_pred)

                layer.weights[width][height] = original_param

                layer.weights[width][height] -= epsilon

                y_pred = mlp._forward(X_chunk)

                loss_minus_epsilon = mlp.loss_fn.value(y_chunk, y_pred)

                layer.weights[width][height] = original_param

                numerical_grad[width, height] = (loss_plus_epsilon - loss_minus_epsilon) / (2 * epsilon)

        layer.weights_grad = numerical_grad

        b = layer.biases

        numerical_grad = np.zeros(shape=b.shape)

        for width in range(b.shape[0]):
            for height in range(b.shape[1]):
                original_param = layer.biases[width][height]

                layer.biases[width][height] += epsilon

                y_pred = mlp._forward(X_chunk)

                loss_plus_epsilon = mlp.loss_fn.value(y_chunk, y_pred)

                layer.biases[width][height] = original_param

                layer.biases[width][height] -= epsilon

                y_pred = mlp._forward(X_chunk)

                loss_minus_epsilon = mlp.loss_fn.value(y_chunk, y_pred)

                layer.biases[width][height] = original_param

                numerical_grad[width, height] = (loss_plus_epsilon - loss_minus_epsilon) / (2 * epsilon)

        layer.bias_grad = numerical_grad

    for layer in mlp.layers:
        layer.optimize()

    mlp.weights = mlp._collect_weights()

    monitor.add_weights(copy.deepcopy(mlp.weights))

monitor.plot()

plt.show()