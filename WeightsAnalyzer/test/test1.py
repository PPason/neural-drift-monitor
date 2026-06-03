import copy

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from sklearn.metrics import accuracy_score
from strlearn.streams import StreamGenerator

from Monitor.Monitor import Monitor
from Visualizer.Loss.LossChart import LossChart
from Visualizer.metrics.PerLayerMetricsChart import PerLayerMetricsChart
from Visualizer.metrics.PerNetMetricsChart import PerNetMetricsChart
from Visualizer.norms.PerLayerNormsChart import PerLayerNormsChart
from Visualizer.norms.PerNetNormsChart import PerNetNormsChart
from Visualizer.trajectory.PerLayerTrajectoryChart import PerLayerTrajectoryChart
from Visualizer.trajectory.PerNetTrajectoryChart import PerNetTrajectoryChart
from WeightsAnalyzer.analyzer.PerLayerAnalyzer import PerLayerAnalyzer
from WeightsAnalyzer.analyzer.PerNetAnalyzer import PerNetAnalyzer
from nn.MLP import MLP
from nn.activation.LeakyReLu import LeakyReLu
from nn.activation.Linear import Linear
from nn.activation.ReLu import ReLu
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

n_chunks = 500

stream = StreamGenerator(n_chunks=n_chunks, chunk_size=300, n_drifts=1, concept_sigmoid_spacing=5)

mlp = MLP(batch_size=300)

mlp.add_optimizer(AdamW())
mlp.add_loss_function(BinaryCrossEntropy())
mlp.add_regularization(Ridge(0.001))

mlp.add_layer(100, ReLu(), He())
mlp.add_layer(1, Sigmoid(), Xavier())

first = True

delta_t = 1

charts = [PerNetMetricsChart(cut_first_n_chunks=0, chart_filter="none")]

monitor = Monitor(charts, delta_t=delta_t)

delta_w_t = []
delta_w_t_minus_1 = []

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

    # if n_chunk > delta_t:
    #     delta_w_t.append(monitor.analyzers[0].get_delta_w_t())
    #     delta_w_t_minus_1.append(monitor.analyzers[0].get_delta_w_t_minus1())

monitor.plot()

# delta_w_t = np.array(delta_w_t)
# delta_w_t_minus_1 = np.array(delta_w_t_minus_1)
#
# delta_w_t = delta_w_t / np.linalg.norm(delta_w_t)
# delta_w_t_minus_1 = delta_w_t_minus_1 / np.linalg.norm(delta_w_t_minus_1)
#
# pca = PCA(n_components=2)
# pca1 = PCA(n_components=2)
#
# after_pca = pca.fit_transform(delta_w_t)
# after_pca1 = pca1.fit_transform(delta_w_t_minus_1)
#
# fig, ax = plt.subplots()
#
# ax.scatter(after_pca[:, 0], after_pca[:, 1], c='blue')
# ax.scatter(after_pca1[:, 0], after_pca1[:, 1], c='red')

loss_chart = LossChart(mlp.errors)
loss_chart.plot()

plt.show()