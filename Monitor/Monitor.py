import numpy as np

from Monitor.PerLayer import PerLayer
from Monitor.PerNet import PerNet
from Monitor.WeightsHistory import WeightsHistory
from Monitor.WeightsHistoryDemanding import WeightsHistoryDemanding
from Visualizer.metrics.MetricsChart import MetricsChart
from Visualizer.utils.normalizations.FilterNormalization import FilterNormalization
from Visualizer.utils.normalizations.LayerNormalization import LayerNormalization
from WeightsAnalyzer.analyzer.PerLayerAnalyzer import PerLayerAnalyzer
from WeightsAnalyzer.analyzer.PerNetAnalyzer import PerNetAnalyzer

class Monitor:

    def __init__(self, charts, animations, delta_t=1):
        self.charts = charts
        self.animations = animations
        self.analyzers = [PerNetAnalyzer(delta_t=delta_t), PerLayerAnalyzer(delta_t=delta_t)]
        self.metrics_charts = []
        self.metrics_charts_indexes = []
        self._inited = False
        self.layer_normalization = LayerNormalization()
        self.weights_history = WeightsHistory()

    def _init(self):
        for i, chart in enumerate(self.charts):
            if isinstance(chart, MetricsChart):
                self.metrics_charts_indexes.append(i)

        for i in reversed(self.metrics_charts_indexes):
            self.metrics_charts.append(self.charts.pop(i))

        self._inited = True

    def _flatten(self, weights):
        return np.concatenate([x.ravel() for x in weights])

    def add_weights(self, weights):
        if not self._inited:
            self._init()

        flattened_weights = self._flatten(weights)
        normalized_weights = self.layer_normalization.normalize(weights)
        normalized_flattened_weights = self._flatten(normalized_weights)

        self.weights_history.put_flattened_layer(weights)
        self.weights_history.put_flattened_net_normalized(normalized_flattened_weights)

        for chart in self.charts:
            if isinstance(chart, WeightsHistoryDemanding):
                continue

            if isinstance(chart, PerLayer):
                chart.add_weights(weights)
            if isinstance(chart, PerNet):
                chart.add_weights(flattened_weights)

        # for metric_chart in self.metrics_charts:
        #     if isinstance(metric_chart, PerLayer):
        self.analyzers[1].analyze(weights)
            # if isinstance(metric_chart, PerNet):
        self.analyzers[0].analyze(flattened_weights)

    def _get_metrics(self, metric_chart):
        metrics = None

        if isinstance(metric_chart, PerNet):
            metrics = []
            for val in self.analyzers[0].get_metrics().values():
                metrics.append(val)

        if isinstance(metric_chart, PerLayer):
            metrics_per_layer = self.analyzers[1].get_metrics()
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
                last_metrics["Per Net"] = self.analyzers[0].get_last_metrics()

            if isinstance(metric_chart, PerLayer):
                last_metrics["Per Layer"] = self.analyzers[1].get_last_metrics()

        return last_metrics

    def plot(self):
        if not self._inited:
            return None

        for chart in self.charts:
            if isinstance(chart, WeightsHistoryDemanding):
                if isinstance(chart, PerNet):
                    chart.add_weights(self.weights_history.history_normalized_net)
                    # chart.add_weights(self.analyzers[0].get_weights_history())
                if isinstance(chart, PerLayer):
                    chart.add_weights(self.weights_history.history_layers)

            chart.plot()

        for animation in self.animations:
            if isinstance(animation, WeightsHistoryDemanding):
                if isinstance(animation, PerNet):
                    animation.add_weights(self.weights_history.history_normalized_net)
                if isinstance(animation, PerLayer):
                    animation.add_weights(self.weights_history.history_layers)

            animation.plot()

        for metric_chart in self.metrics_charts:
            metric_chart.set_metrics(self._get_metrics(metric_chart))
            metric_chart.plot()

        for i, metric_chart in zip(self.metrics_charts_indexes, self.metrics_charts):
            self.charts.insert(i, metric_chart)

        return None