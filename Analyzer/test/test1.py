import copy
import matplotlib.pyplot as plt
from strlearn.streams import StreamGenerator
from Monitor.Monitor import Monitor
from Visualizer.Loss.LossChart import LossChart
from Visualizer.direction_trajectory.PerNetDirectionTrajectoryChart import PerNetDirectionTrajectoryChart
from Visualizer.kde.heatmap.PerLayerWeightsHeatmapAnimation import PerLayerWeightsHeatMapAnimation
from Visualizer.kde.heatmap.PerLayerWeightsHeatmapChart import PerLayerWeightsHeatMapChart
from Visualizer.kde.heatmap.PerNetWeightsHeatMapAnimation import PerNetWeightsHeatMapAnimation
from Visualizer.kde.heatmap.PerNetWeightsHeatmapChart import PerNetWeightsHeatMapChart
from Visualizer.metrics.PerLayerMetricsChart import PerLayerMetricsChart
from Visualizer.metrics.PerNetMetricsChart import PerNetMetricsChart
from Visualizer.special_trajectory.PerLayerSpecialTrajectoryChart import PerLayerSpecialTrajectoryChart
from Visualizer.special_trajectory.PerNetSpecialTrajectoryChart import PerNetSpecialTrajectoryChart
from Visualizer.trajectory.PerLayerTrajectoryChart import PerLayerTrajectoryChart
from Visualizer.trajectory.PerNetTrajectoryChart import PerNetTrajectoryChart
from nn.MLP import MLP
from nn.activation.LeakyReLU import LeakyReLU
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
from nn.regularization.Lasso import Lasso
from nn.regularization.Ridge import Ridge

n_chunks = 1000

stream = StreamGenerator(n_chunks=n_chunks, chunk_size=200, n_drifts=0)

mlp = MLP(batch_size=200)

mlp.add_optimizer(GradientDescent())
mlp.add_loss_function(SoftmaxCrossEntropy())
# mlp.add_regularization(Ridge(0.0001))

# mlp.add_layer(100, ReLU(), He())
mlp.add_layer(100, ReLU(), He())
mlp.add_layer(2, Linear(), Xavier())

first = True

delta_t = 1

charts = [PerNetTrajectoryChart(filename="1000_gd_abrupt_trajectory", save_chart=True),
          PerNetDirectionTrajectoryChart(filename="1000_gd_abrupt_direction_trajectory", save_chart=True),
          PerNetSpecialTrajectoryChart(filename="1000_gd_abrupt_special_trajectory", save_chart=True)]

animations = []

monitor = Monitor(charts, animations, delta_t=delta_t)

for n_chunk in range(n_chunks):
    X_chunk, y_chunk = stream.get_chunk()

    mlp.partial_fit(X_chunk, y_chunk, classes=[0,1])
    monitor.add_weights(copy.deepcopy(mlp.weights))

monitor.plot()