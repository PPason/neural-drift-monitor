import copy

import numpy as np
import matplotlib.pyplot as plt
from strlearn.streams import StreamGenerator
from Monitor.Monitor import Monitor
from PostHocDetector.Calibrator import Calibrator
from PostHocDetector.EMADetector import EMADetector
from Visualizer.detection.DetectionChart import DetectionChart
from nn.MLP import MLP
from nn.activation.ReLU import ReLU
from nn.activation.Sigmoid import Sigmoid
from nn.initializer.He import He
from nn.initializer.Xavier import Xavier
from nn.loss.BinaryCrossEntropy import BinaryCrossEntropy
from nn.optimizer.Adam import Adam

n_chunks = 500

stream = StreamGenerator(n_chunks=n_chunks, chunk_size=200, n_drifts=5)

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

velocities = monitor.analyzers[0].get_metrics()["velocity"][delta_t+1:]
ema_velocities = monitor.analyzers[0].get_metrics()["ema_velocity"][delta_t+1:]

# calibrator = Calibrator(mlp)
# threshold, min_length = calibrator.calibrate_ema()

# print(threshold) # 0.015605334959753473
# print(min_length) # 7.0

threshold = 0.0037382758842762496
min_length = 7

detector = EMADetector(threshold=threshold, min_length=min_length)
detections = detector.detect(velocities, ema_velocities)

signal = np.array(velocities) -  np.array(ema_velocities)

detections_chart = DetectionChart(signal, detections, threshold)
detections_chart.plot()

plt.show()