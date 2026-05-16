# OLD VERSION, DOESN'T WORK ANYMORE



# import numpy as np
# import matplotlib.pyplot as plt
#
# from sklearn.metrics import accuracy_score
# from strlearn.streams import StreamGenerator
#
# from Visualizer.metrics.PerLayerMetricsChart import PerLayerMetricsChart
# from Visualizer.metrics.PerNetMetricsChart import PerNetMetricsChart
# from Visualizer.norms.PerLayerNormsChart import PerLayerNormsChart
# from Visualizer.norms.PerNetNormsChart import PerNetNormsChart
# from Visualizer.trajectory.PerLayerTrajectoryChart import PerLayerTrajectoryChart
# from Visualizer.trajectory.PerNetTrajectoryChart import PerNetTrajectoryChart
# from WeightsAnalyzer.analyzer.Analyzer_old import Analyzer
# from nn.MLP import MLP
# from nn.activation.LeakyReLu import LeakyReLu
# from nn.activation.Linear import Linear
# from nn.activation.ReLu import ReLu
# from nn.activation.Sigmoid import Sigmoid
# from nn.initializer.He import He
# from nn.initializer.Xavier import Xavier
# from nn.loss.BinaryCrossEntropy import BinaryCrossEntropy
# from nn.loss.MAE import MAE
# from nn.loss.MSE import MSE
# from nn.optimizer.AdaGrad import AdaGrad
# from nn.optimizer.Adam import Adam
# from nn.optimizer.GradientDescent import GradientDescent
# from nn.optimizer.GradientDescentMomentum import GradientDescentMomentum
# from nn.optimizer.RMSprop import RMSprop
#
# from nn.regularization.Lasso import Lasso
# from nn.regularization.Ridge import Ridge
#
# n_chunks = 1000
#
# stream = StreamGenerator(n_chunks=n_chunks, chunk_size=300, n_drifts=0, random_state=1231)
#
# mlp = MLP(random_state=1231)
#
# mlp.add_optimizer(Adam(learning_rate=0.001))
# mlp.add_loss_function(MSE())
# #mlp.add_regularization(Ridge(l=0.0001))
#
# mlp.add_layer(64, ReLu(), He())
# mlp.add_layer(32, ReLu(), He())
# #mmlp.add_layer(8, ReLu(), He())
# mlp.add_layer(1, Sigmoid(), Xavier())
#
# accuracies = []
#
# first = True
#
# n_layers = 3
#
# #analyzer = Analyzer(n_layers=n_layers, type="per_layer")
# analyzer_per_net = Analyzer(n_layers=3, type="per_layer")
#
# #norms_chart = PerLayerNormsChart(n_layers=n_layers)
# #per_net_norms_chart = PerNetNormsChart()
#
# #trajectory_chart = PerLayerTrajectoryChart(n_layers=n_layers, method="pca")
# #per_net_trajectory_chart = PerNetTrajectoryChart(method="pca")
#
# for n_chunk in range(n_chunks):
#     X_chunk, y_chunk = stream.get_chunk()
#
#     if first:
#         analyzer_per_net.ultra_precise_initial_analyze(mlp.initializer_layers_manually_and_get_weights(X_chunk))
#         #analyzer_per_net.ultra_precise_initial_analyze(weights)
#         mlp.partial_fit(X_chunk, y_chunk)
#         first = False
#         #analyzer.initial_analyze(mlp.weights.copy())
#         analyzer_per_net.initial_analyze(mlp.weights.copy())
#         #trajectory_chart.add_weights(mlp.weights)
#         #per_net_trajectory_chart.add_weights(mlp.weights)
#         continue
#
#     weights = mlp.weights.copy()
#
#     predictions = mlp.predict(X_chunk)
#
#     accuracies.append(accuracy_score(y_chunk, predictions))
#
#     mlp.partial_fit(X_chunk, y_chunk)
#
#     #analyzer.analyze(weights)
#     analyzer_per_net.analyze(weights)
#     #norms_chart.add_weights(mlp.weights)
#     #per_net_norms_chart.add_weights(mlp.weights)
#     #trajectory_chart.add_weights(mlp.weights)
#     #per_net_trajectory_chart.add_weights(mlp.weights)
#
# errors = mlp.errors
# velocities = analyzer_per_net.get_velocities()
# accelerations = analyzer_per_net.get_accelerations()
# cosine_similarities = analyzer_per_net.get_cosine_similarities()
# ema_velocities = analyzer_per_net.get_ema_velocities()
#
# metrics = [velocities, accelerations, cosine_similarities, ema_velocities]
# metrics_names = ["Velocity", "Acceleration", "Cosine similarity", "EMA velocity"]
#
# per_net_metrics_chart = PerLayerMetricsChart(metrics, metrics_names, cut_first_n_chunks=50)
# per_net_metrics_chart.plot()
# #per_net_metrics_chart.save()
#
# #norms_chart.plot()
# #trajectory_chart.plot()
# #per_net_norms_chart.plot()
# #per_net_trajectory_chart.plot()
#
# fig, ax = plt.subplots(nrows=1, ncols=1)
# #fig2, ax2 = plt.subplots(nrows=1, ncols=1)
#
# #ax[0].plot(np.arange(1,n_chunks), accuracies)
# ax.plot(np.arange(n_chunks), errors)
# ax.set_title("Loss over n batch")
# ax.set_xlabel("n batch")
# ax.set_ylabel("loss")
#
# #ax2.plot(np.arange(n_chunks), errors, label="loss")
# #ax2.plot(np.arange(n_chunks), velocities[0, :], label="velocity layer 1")
# #ax2.plot(np.arange(n_chunks), velocities[1, :], label="velocity layer 2")
# #ax2.plot(np.arange(n_chunks), velocities[2, :], label="velocity layer 3")
#
# #ax2.legend()
#
# plt.show()