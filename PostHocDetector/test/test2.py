import copy
import numpy as np
import matplotlib.pyplot as plt
from strlearn.streams import StreamGenerator
from Monitor.Monitor import Monitor
from PostHocDetector.Calibrator import Calibrator
from PostHocDetector.VelocityDetector import VelocityDetector
from nn.MLP import MLP
from nn.activation.ReLU import ReLU
from nn.activation.Sigmoid import Sigmoid
from nn.initializer.He import He
from nn.initializer.Xavier import Xavier
from nn.loss.BinaryCrossEntropy import BinaryCrossEntropy
from nn.optimizer.Adam import Adam

n_drifts = 10

if n_drifts != 0:
    n_chunks = n_drifts * 150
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
# t, m  = calibrator.calibrate_velocity()

# print(t) # 0.03646897308103052
# print(m) # 19.849999999999998

threshold = 0.03646897308103052
min_length = 20

velocities = monitor.analyzers[0].get_metrics()["velocity"][delta_t+1:]

detector = VelocityDetector(threshold=threshold, min_length=min_length, grace_period=warmup)
detections = detector.detect(velocities)

signal = np.array(velocities)

# print(detections)

print(detector.detected_chunks)

fig, ax = plt.subplots()

ax.plot(signal)
ax.hlines(detector.threshold, xmin=0, xmax=len(velocities), color='r')

for i in range(len(detections)):
    ax.axvspan(xmin=detections[i][0], xmax=detections[i][1], color='r', alpha=0.5)

plt.show()