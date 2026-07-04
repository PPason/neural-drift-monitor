import copy

import numpy as np
import matplotlib.pyplot as plt
import strlearn
from sklearn.decomposition import PCA

from sklearn.metrics import accuracy_score
from strlearn.streams import StreamGenerator

from Monitor.Monitor import Monitor
from PostHocDetector.Calibrator import Calibrator
from PostHocDetector.EMADetector import EMADetector
from PostHocDetector.VelocityDetector import VelocityDetector
from Visualizer.Loss.LossChart import LossChart
from Visualizer.kde.distance.PerLayerDistanceChart import PerLayerDistanceChart
from Visualizer.kde.distance.PerNetDistanceChart import PerNetDistanceChart
from Visualizer.kde.heatmap.PerLayerWeightsHeatmapAnimation import PerLayerWeightsHeatMapAnimation
from Visualizer.kde.heatmap.PerLayerWeightsHeatmapChart import PerLayerWeightsHeatMapChart
from Visualizer.kde.heatmap.PerNetWeightsHeatMapAnimation import PerNetWeightsHeatMapAnimation
from Visualizer.kde.heatmap.PerNetWeightsHeatmapChart import PerNetWeightsHeatMapChart
from Visualizer.metrics.PerLayerMetricsChart import PerLayerMetricsChart
from Visualizer.metrics.PerNetMetricsChart import PerNetMetricsChart
from Visualizer.norms.PerLayerNormsChart import PerLayerNormsChart
from Visualizer.norms.PerNetNormsChart import PerNetNormsChart
from Visualizer.trajectory.PerLayerTrajectoryChart import PerLayerTrajectoryChart
from Visualizer.trajectory.PerNetTrajectoryChart import PerNetTrajectoryChart
from WeightsAnalyzer.analyzer.PerLayerAnalyzer import PerLayerAnalyzer
from WeightsAnalyzer.analyzer.PerNetAnalyzer import PerNetAnalyzer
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
from nn.optimizer.AdaGrad import AdaGrad
from nn.optimizer.Adam import Adam
from nn.optimizer.GradientDescent import GradientDescent
from nn.optimizer.GradientDescentMomentum import GradientDescentMomentum
from nn.optimizer.RMSprop import RMSprop
from nn.optimizer.AdamW import AdamW

from nn.regularization.Lasso import Lasso
from nn.regularization.Ridge import Ridge

n_drifts = 4

if n_drifts != 0:
    n_chunks = n_drifts * 200
else:
    n_chunks = 200

stream = StreamGenerator(n_chunks=n_chunks, chunk_size=200, n_drifts=n_drifts, concept_sigmoid_spacing=999)

mlp = MLP(batch_size=200)

mlp.add_optimizer(Adam())
mlp.add_loss_function(BinaryCrossEntropy())
# mlp.add_regularization(Ridge(0.0001))

mlp.add_layer(100, ReLU(), He())
mlp.add_layer(100, ReLU(), He())
mlp.add_layer(1, Sigmoid(), Xavier())

first = True

delta_t = 1

charts = []

animations = []

monitor = Monitor(charts, animations, delta_t=delta_t)

for n_chunk in range(n_chunks):
    X_chunk, y_chunk = stream.get_chunk()

    mlp.partial_fit(X_chunk, y_chunk, classes=[0,1])
    monitor.add_weights(copy.deepcopy(mlp.weights))

monitor.plot()

warmup = 50

# calibrator = Calibrator(model=mlp, percentile=99, warmup=warmup)
# threshold = calibrator.calibrate_velocity()

# print(threshold) # 0.03001696694393264

threshold = 0.03001696694393264
min_length = 13

velocities = monitor.analyzers[0].get_metrics()["velocity"][delta_t+1:]

detector = VelocityDetector(threshold=threshold, min_length=min_length, grace_period=warmup)
detections = detector.detect(velocities)

signal = np.array(velocities)

# print(detections)

fig, ax = plt.subplots()

ax.plot(signal)
ax.hlines(detector.threshold, xmin=0, xmax=len(velocities), color='r')

for i in range(len(detections)):
    ax.axvspan(xmin=detections[i][0], xmax=detections[i][1], color='r', alpha=0.5)

plt.show()