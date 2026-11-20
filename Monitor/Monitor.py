import numpy as np
from Visualizer.PerLayer import PerLayer
from Visualizer.PerNet import PerNet
from Monitor.WeightsHistory import WeightsHistory
from Quantifier.Quantifier import Quantifier
from Visualizer.direction_trajectory.DirectionTrajectoryChart import DirectionTrajectoryChart
from Visualizer.kde.driftmap.DriftMapChart import DriftMapChart
from Visualizer.kde.heatmap.WeightsHeatMapAnimation import WeightsHeatMapAnimation
from Visualizer.kde.heatmap.WeightsHeatmapChart import WeightsHeatMapChart
from Visualizer.metrics.MetricsChart import MetricsChart
from Visualizer.special_trajectory.SpecialTrajectoryChart import SpecialTrajectoryChart
from Visualizer.trajectory.TrajectoryChart import TrajectoryChart
from Analyzer.analyzer.PerLayerAnalyzer import PerLayerAnalyzer
from Analyzer.analyzer.PerNetAnalyzer import PerNetAnalyzer

class Monitor:

    def __init__(self, charts, animations, delta_t=1):
        self.charts = charts
        self.animations = animations
        self.per_net_analyzer = PerNetAnalyzer(delta_t=delta_t)
        self.per_layer_analyzer = PerLayerAnalyzer(delta_t=delta_t)
        self.metrics_charts = []
        self.metrics_charts_indexes = []
        self._inited = False
        self.weights_history = WeightsHistory()
        self.quantifier = Quantifier()
        self.mlp_losses = None

    def _init(self):
        for i, chart in enumerate(self.charts):
            if isinstance(chart, MetricsChart):
                self.metrics_charts_indexes.append(i)

        for i in reversed(self.metrics_charts_indexes):
            self.metrics_charts.append(self.charts.pop(i))

        self._inited = True

    def _flatten(self, weights):
        return np.concatenate([x.ravel() for x in weights])

    def _merge_weights_and_biases(self, weights, biases):
        params = []

        for w, b in zip(weights, biases):
            params.append(np.concatenate([w.ravel(), b.ravel()]))

        return params

    def add_weights(self, weights):
        if not self._inited:
            self._init()

        flattened_weights = self._flatten(weights)

        self.weights_history.put_layer(weights)
        self.weights_history.put_flattened_net(flattened_weights)

        self.per_net_analyzer.analyze(flattened_weights)
        self.per_layer_analyzer.analyze(weights)

    def add_weights_and_biases(self, weights, biases):
        if not self._inited:
            self._init()

        params = self._merge_weights_and_biases(weights, biases)

        flattened_params = self._flatten(params)

        self.weights_history.put_layer(params)
        self.weights_history.put_flattened_net(flattened_params)

        self.per_net_analyzer.analyze(flattened_params)
        self.per_layer_analyzer.analyze(params)

    def _get_metrics(self, metric_chart):
        metrics = None

        if isinstance(metric_chart, PerNet):
            metrics = []
            for val in self.per_net_analyzer.get_metrics().values():
                metrics.append(val)

        if isinstance(metric_chart, PerLayer):
            metrics_per_layer = self.per_layer_analyzer.get_metrics()
            metrics = [[], [], [], []]

            for n_of_layer, m in metrics_per_layer.items():
                for i, (metric, values) in enumerate(m.items()):
                    metrics[i].append(values)

        return metrics

    def get_last_metrics(self):
        if not self._inited:
            return None

        last_metrics = {}

        for metric_chart in self.metrics_charts:
            if isinstance(metric_chart, PerNet):
                last_metrics["Per Net"] = self.per_net_analyzer.get_last_metrics()

            if isinstance(metric_chart, PerLayer):
                last_metrics["Per Layer"] = self.per_layer_analyzer.get_last_metrics()

        return last_metrics

    def plot(self):
        if not self._inited:
            return None

        pca_net, var_net = self.quantifier.pca(self.weights_history.history_net)
        pca_layers, var_layers = [], []

        pca_net_diff, var_net_diff = self.quantifier.pca(np.diff(self.weights_history.history_net, axis=0))
        pca_layers_diff, var_layers_diff = [], []

        for n_layer in range(self.weights_history.n_layers):
            pca, var = self.quantifier.pca(self.weights_history.history_layer[n_layer])
            pca_layers.append(pca)
            var_layers.append(var)

            pca_diff, var_diff = self.quantifier.pca(np.diff(self.weights_history.history_layer[n_layer], axis=0))
            pca_layers_diff.append(pca_diff)
            var_layers_diff.append(var_diff)

        self.quantifier.history.put_pca_net(pca_net, var_net)
        self.quantifier.history.put_pca_layer(pca_layers, var_layers)

        self.quantifier.history.put_pca_diff_net(pca_net_diff, var_net_diff)
        self.quantifier.history.put_pca_diff_layer(pca_layers_diff, var_layers_diff)

        for chart in self.charts:
            if isinstance(chart, WeightsHeatMapChart):
                if isinstance(chart, PerNet):
                    kernel_bandwidth = chart.kernel_bandwidth
                    density, used_kernel_bandwidth, coordinates = self.quantifier.kde(self.quantifier.history.history_pca_net, kernel_bandwidth)

                    chart.add_weights([density, used_kernel_bandwidth, coordinates])

                if isinstance(chart, PerLayer):
                    kernel_bandwidths = chart.kernel_bandwidth

                    densities = []
                    used_kernel_bandwidths = []
                    coordinatess = []

                    for n_layer in range(self.weights_history.n_layers):
                        density, used_kernel_bandwidth, coordinates = self.quantifier.kde(self.quantifier.history.history_pca_layer[n_layer], kernel_bandwidths[n_layer])
                        densities.append(density)
                        used_kernel_bandwidths.append(used_kernel_bandwidth)
                        coordinatess.append(coordinates)

                    chart.add_weights([densities, used_kernel_bandwidths, coordinatess])

            if isinstance(chart, DriftMapChart):
                if isinstance(chart, PerNet):
                    kernel_bandwidth = chart.kernel_bandwidth

                    _, used_kernel_bandwidth, _ = self.quantifier.kde(self.quantifier.history.history_pca_net, kernel_bandwidth)

                    chart.used_kernel_bandwidth = used_kernel_bandwidth

                    values = []

                    for n_window_size in chart.windows_sizes:

                        values_window = []

                        for i in range(n_window_size, self.quantifier.history.history_pca_net.shape[0] - n_window_size, chart.step_size):
                            window1 = self.quantifier.history.history_pca_net[i-n_window_size:i, :]
                            window2 = self.quantifier.history.history_pca_net[i:i+n_window_size, :]

                            values_window.append(self.quantifier.hellinger_distance_kde(window1, window2, used_kernel_bandwidth))

                        values.append(values_window)

                    chart.add_weights(values)

                if isinstance(chart, PerLayer):
                    kernel_bandwidths = chart.kernel_bandwidth

                    used_kernel_bandwidths = []

                    for n_layer in range(self.weights_history.n_layers):
                        _, used_kernel_bandwidth, _ = self.quantifier.kde(self.quantifier.history.history_pca_layer[n_layer], kernel_bandwidths[n_layer])
                        used_kernel_bandwidths.append(used_kernel_bandwidth)

                    chart.used_kernel_bandwidth = used_kernel_bandwidths

                    values = []

                    for n_layer in range(self.weights_history.n_layers):
                        values_layer = []

                        for n_window_size in chart.windows_sizes:
                            values_window = []

                            for i in range(n_window_size, self.quantifier.history.history_pca_net.shape[0] - n_window_size, chart.step_size):
                                window1 = self.quantifier.history.history_pca_layer[n_layer][i-n_window_size:i, :]
                                window2 = self.quantifier.history.history_pca_layer[n_layer][i:i+n_window_size, :]

                                values_window.append(self.quantifier.hellinger_distance_kde(window1, window2, used_kernel_bandwidths[n_layer]))

                            values_layer.append(values_window)

                        values.append(values_layer)

                    chart.add_weights(values)

            if isinstance(chart, TrajectoryChart):
                if isinstance(chart, PerNet):
                    chart.add_weights([self.quantifier.history.history_pca_net, self.quantifier.history.pca_variance_net])
                    chart.loss = self.mlp_losses

                if isinstance(chart, PerLayer):
                    chart.add_weights([self.quantifier.history.history_pca_layer, self.quantifier.history.pca_variance_layer])
                    chart.loss = self.mlp_losses

            if isinstance(chart, DirectionTrajectoryChart):
                if isinstance(chart, PerNet):
                    chart.add_weights([self.quantifier.history.history_diff_pca_net, self.quantifier.history.pca_variance_diff_net])

                if isinstance(chart, PerLayer):
                    chart.add_weights([self.quantifier.history.history_diff_pca_layer, self.quantifier.history.pca_variance_diff_layer])

            if isinstance(chart, SpecialTrajectoryChart):
                if isinstance(chart, PerNet):
                    data = np.diff(self.weights_history.history_net, axis=0)

                    _, variance, eigen_vectors = self.quantifier.pca(data=data, return_eigen_vectors=True)

                    pca = (self.weights_history.history_net - self.weights_history.history_net[0]) @ eigen_vectors.T

                    chart.add_weights(
                        [pca, variance])

                    chart.loss = self.mlp_losses

                if isinstance(chart, PerLayer):
                    pca_to_vis = []
                    var_to_vis = []

                    for n_layer in range(self.weights_history.n_layers):
                        data = np.diff(self.weights_history.history_layer[n_layer], axis=0)

                        _, variance, eigen_vectors = self.quantifier.pca(data=data, return_eigen_vectors=True)

                        pca = (self.weights_history.history_layer[n_layer] - self.weights_history.history_layer[n_layer][0]) @ eigen_vectors.T

                        pca_to_vis.append(pca)
                        var_to_vis.append(variance)

                    chart.add_weights([pca_to_vis, var_to_vis])

                    chart.loss = self.mlp_losses

            chart.plot()

        for animation in self.animations:
            if isinstance(animation, WeightsHeatMapAnimation):
                if isinstance(animation, PerNet):
                    window_size = animation.window_size
                    kernel_bandwidth = animation.kernel_bandwidth

                    _, used_kernel_bandwidth, _ = self.quantifier.kde(self.quantifier.history.history_pca_net, kernel_bandwidth)

                    x_min, x_max = self.quantifier.history.history_pca_net[:, 0].min() -1, self.quantifier.history.history_pca_net[:, 0].max() + 1
                    y_min, y_max = self.quantifier.history.history_pca_net[:, 1].min() -1, self.quantifier.history.history_pca_net[:, 1].max() + 1

                    densities = []

                    for i in range(int(len(self.quantifier.history.history_pca_net)/window_size)):
                        density, _, _ = self.quantifier.kde(self.quantifier.history.history_pca_net[i*window_size:(i+1)*window_size, :], used_kernel_bandwidth, [x_min, x_max, y_min, y_max])

                        densities.append(density)

                    animation.add_weights([densities, used_kernel_bandwidth, [x_min, x_max, y_min, y_max]])

                if isinstance(animation, PerLayer):
                    window_size = animation.window_size
                    kernel_bandwidths = animation.kernel_bandwidth

                    min_maxes = []

                    for n_layer in range(self.weights_history.n_layers):
                        x_min, x_max = self.quantifier.history.history_pca_layer[n_layer][:, 0].min() - 1, self.quantifier.history.history_pca_layer[n_layer][:, 0].max() + 1
                        y_min, y_max = self.quantifier.history.history_pca_layer[n_layer][:, 1].min() - 1, self.quantifier.history.history_pca_layer[n_layer][:, 1].max() + 1

                        min_maxes.append([x_min, x_max, y_min, y_max])

                    densities = []
                    used_kernel_bandwidths = []

                    for n_layer in range(self.weights_history.n_layers):
                        _, used_kernel_bandwidth, _ = self.quantifier.kde(self.quantifier.history.history_pca_layer[n_layer], kernel_bandwidths[n_layer], min_maxes[n_layer])
                        used_kernel_bandwidths.append(used_kernel_bandwidth)

                    for n_layer in range(self.weights_history.n_layers):
                        dens = []

                        for i in range(int(len(self.quantifier.history.history_pca_net) / window_size)):
                            density, _, _ = self.quantifier.kde(self.quantifier.history.history_pca_layer[n_layer][i * window_size:(i + 1) * window_size, :], used_kernel_bandwidths[n_layer], min_maxes[n_layer])

                            dens.append(density)

                        densities.append(dens)

                    animation.add_weights([densities, used_kernel_bandwidths, min_maxes])

            animation.plot()

        for metric_chart in self.metrics_charts:
            metric_chart.set_metrics(self._get_metrics(metric_chart))
            metric_chart.plot()

        for i, metric_chart in zip(self.metrics_charts_indexes, self.metrics_charts):
            self.charts.insert(i, metric_chart)

        return None