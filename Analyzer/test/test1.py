import copy
import matplotlib.pyplot as plt
from strlearn.streams import StreamGenerator
from Monitor.Monitor import Monitor
from Visualizer.Loss.LossChart import LossChart
from Visualizer.kde.heatmap.PerLayerWeightsHeatmapAnimation import PerLayerWeightsHeatMapAnimation
from Visualizer.kde.heatmap.PerLayerWeightsHeatmapChart import PerLayerWeightsHeatMapChart
from Visualizer.kde.heatmap.PerNetWeightsHeatMapAnimation import PerNetWeightsHeatMapAnimation
from Visualizer.kde.heatmap.PerNetWeightsHeatmapChart import PerNetWeightsHeatMapChart
from Visualizer.metrics.PerLayerMetricsChart import PerLayerMetricsChart
from Visualizer.metrics.PerNetMetricsChart import PerNetMetricsChart
from Visualizer.trajectory.PerLayerTrajectoryChart import PerLayerTrajectoryChart
from Visualizer.trajectory.PerNetTrajectoryChart import PerNetTrajectoryChart
from Analyzer.analyzer.PerLayerAnalyzer import PerLayerAnalyzer
from Analyzer.analyzer.PerNetAnalyzer import PerNetAnalyzer
from nn.MLP import MLP
from nn.activation.LeakyReLU import LeakyReLu
from nn.activation.Linear import Linear
from nn.activation.ReLU import ReLU
from nn.activation.Sigmoid import Sigmoid
from nn.initializer.He import He
from nn.initializer.Xavier import Xavier
from nn.loss.BinaryCrossEntropy import BinaryCrossEntropy
from nn.loss.MAE import MAE
from nn.loss.MSE import MSE
from nn.loss.SoftmaxCrossEntropy import SoftmaxCrossEntropy
from nn.optimizer.Adam import Adam
from nn.optimizer.GradientDescent import GradientDescent
from nn.optimizer.GradientDescentMomentum import GradientDescentMomentum
from nn.optimizer.AdamW import AdamW

from nn.regularization.Lasso import Lasso
from nn.regularization.Ridge import Ridge

n_chunks = 500

stream = StreamGenerator(n_chunks=n_chunks, chunk_size=200, n_drifts=2, concept_sigmoid_spacing=999)

mlp = MLP(batch_size=200)

mlp.add_optimizer(Adam())
mlp.add_loss_function(SoftmaxCrossEntropy())
# mlp.add_regularization(Ridge(0.0001))

# mlp.add_layer(100, ReLU(), He())
mlp.add_layer(100, ReLU(), He())
mlp.add_layer(2, Linear(), Xavier())

first = True

delta_t = 1

charts = [PerNetMetricsChart(), PerLayerMetricsChart(), PerNetTrajectoryChart(), PerLayerTrajectoryChart(), PerNetWeightsHeatMapChart(kernel_bandwidth="silverman"), PerLayerWeightsHeatMapChart(kernel_bandwidth=["scott", "silverman"])]

animations = [PerNetWeightsHeatMapAnimation(kernel_bandwidth=0.15), PerLayerWeightsHeatMapAnimation(kernel_bandwidth=[0.3, 0.2])]

monitor = Monitor(charts, animations, delta_t=delta_t)

for n_chunk in range(n_chunks):
    X_chunk, y_chunk = stream.get_chunk()

    if first:
        mlp.partial_fit(X_chunk, y_chunk, classes=[0,1])
        first = False
        monitor.add_weights(mlp.weights.copy())
        continue

    predictions = mlp.predict(X_chunk)

    mlp.partial_fit(X_chunk, y_chunk)
    monitor.add_weights(copy.deepcopy(mlp.weights))

monitor.plot()

loss_chart = LossChart(mlp.losses)
loss_chart.plot()

plt.show()