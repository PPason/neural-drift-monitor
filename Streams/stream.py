import pandas as pd
import strlearn as sl
import copy
import numpy as np
from matplotlib import pyplot as plt
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from Monitor.Monitor import Monitor
from Visualizer.Loss.LossChart import LossChart
from Visualizer.metrics.PerNetMetricsChart import PerNetMetricsChart
from nn.MLP import MLP
from nn.activation.Linear import Linear
from nn.activation.ReLU import ReLU
from nn.activation.Sigmoid import Sigmoid
from nn.initializer.He import He
from nn.initializer.Xavier import Xavier
from nn.loss.BinaryCrossEntropy import BinaryCrossEntropy
from nn.loss.SoftmaxCrossEntropy import SoftmaxCrossEntropy
from nn.optimizer.Adam import Adam
from nn.optimizer.AdamW import AdamW
from nn.regularization.Ridge import Ridge

def get_amount_of_classes(path):

    df = pd.read_csv(path)

    y = df.iloc[:, -1].to_numpy()

    unique_classes = np.unique(y)

    return unique_classes.tolist(), len(y)

path = "real/INSECTS gradual_balanced.csv"

classes, amount = get_amount_of_classes(path)

mapped_classes = [i for i in range(len(classes))]

stream = sl.streams.CSVParser(path, chunk_size=120)

mlp = MLP(batch_size=120)

mlp.add_optimizer(Adam())
mlp.add_loss_function(SoftmaxCrossEntropy())
#mlp.add_regularization(Ridge(0.001))

mlp.add_layer(100, ReLU(), He())
mlp.add_layer(100, ReLU(), He())
mlp.add_layer(6, Linear(), Xavier())

delta_t = 1

charts = [PerNetMetricsChart()]

animations = []

monitor = Monitor(charts, animations, delta_t=delta_t)

mean = None
std = None

accuracies = []

while not stream.is_dry():
    X_chunk, y_chunk = stream.get_chunk()

    if X_chunk.shape[0] == 0:
        break

    if mean is None and std is None:
        mean = np.mean(X_chunk, axis=0)
        std = np.std(X_chunk, axis=0)
        std[std == 0] = 1

    X_chunk = (X_chunk - mean) / std

    mapped_y = []

    for i, label in enumerate(y_chunk):
        mapped_y.append(mapped_classes[classes.index(label)])

    mlp.partial_fit(X_chunk, np.array(mapped_y), classes=classes)
    monitor.add_weights(copy.deepcopy(mlp.weights))

    accuracies.append(accuracy_score(mapped_y, mlp.predict(X_chunk)))

monitor.plot()

lossChart = LossChart(mlp.errors)
lossChart.plot()

fig, ax = plt.subplots()

ax.plot(accuracies)

plt.show()