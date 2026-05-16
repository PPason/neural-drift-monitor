import numpy as np

from Monitor.PerLayer import PerLayer
from Monitor.PerNet import PerNet
from Visualizer.metrics.MetricsChart import MetricsChart

class Monitor:

    def __init__(self, charts, analyzer):
        self.charts = charts
        self.analyzer = analyzer
        self.metrics_chart = None
        self._inited = False

    def _init(self):
        for i, chart in enumerate(self.charts):
            if isinstance(chart, MetricsChart):
                self.metrics_chart = self.charts.pop(i)
                self.i = i

        self._inited = True

    def _flatten(self, weights):
        return np.concatenate([x.ravel() for x in weights])

    def add_weights(self, weights):
        if not self._inited:
            self._init()

        flattened_weights = self._flatten(weights)

        for chart in self.charts:
            if isinstance(chart, PerLayer):
                chart.add_weights(weights)
            if isinstance(chart, PerNet):
                chart.add_weights(flattened_weights)

        if isinstance(self.analyzer, PerLayer):
            self.analyzer.analyze(weights)

        if isinstance(self.analyzer, PerNet):
            self.analyzer.analyze(flattened_weights)

    def _get_metrics(self):
        metrics = None

        if isinstance(self.metrics_chart, PerNet):
            metrics = []
            for val in self.analyzer.get_metrics().values():
                metrics.append(val)

        if isinstance(self.metrics_chart, PerLayer):
            metrics_per_layer = self.analyzer.get_metrics()
            metrics = [[], [], [], []]

            for n_of_layer, m in metrics_per_layer.items():
                for i, (metric, values) in enumerate(m.items()):
                    metrics[i].append(values)

        return metrics

    def plot(self):
        for chart in self.charts:
            chart.plot()

        self.metrics_chart.set_metrics(self._get_metrics())
        self.metrics_chart.plot()

        self.charts.insert(self.i, self.metrics_chart)