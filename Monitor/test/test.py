import numpy as np
import matplotlib.pyplot as plt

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
from nn.optimizer.AdaGrad import AdaGrad
from nn.optimizer.Adam import Adam
from nn.optimizer.GradientDescent import GradientDescent
from nn.optimizer.GradientDescentMomentum import GradientDescentMomentum
from nn.optimizer.RMSprop import RMSprop

from nn.regularization.Lasso import Lasso
from nn.regularization.Ridge import Ridge

n_chunks = 1000

stream = StreamGenerator(n_chunks=n_chunks, chunk_size=300, n_drifts=1, concept_sigmoid_spacing=5, random_state=1231)

mlp = MLP(random_state=1231)

mlp.add_optimizer(Adam())
mlp.add_loss_function(MSE())
#mlp.add_regularization(Ridge(l=0.0001))

mlp.add_layer(64, ReLu(), He())
mlp.add_layer(32, ReLu(), He())
#mmlp.add_layer(8, ReLu(), He())
mlp.add_layer(1, Sigmoid(), Xavier())

first = True

charts = [PerLayerMetricsChart(cut_first_n_chunks=50), PerNetMetricsChart(cut_first_n_chunks=50), PerLayerTrajectoryChart(), PerNetNormsChart()]

monitor = Monitor(charts)

for n_chunk in range(n_chunks):
    X_chunk, y_chunk = stream.get_chunk()

    if first:
        mlp.partial_fit(X_chunk, y_chunk)
        first = False
        monitor.add_weights(mlp.weights.copy())
        continue

    weights = mlp.weights.copy()

    predictions = mlp.predict(X_chunk)

    mlp.partial_fit(X_chunk, y_chunk)
    monitor.add_weights(weights)

    print(monitor.get_last_metrics()["Per Layer"][2])

monitor.plot()

#loss_chart = LossChart(mlp.errors)
#loss_chart.plot()

plt.show()