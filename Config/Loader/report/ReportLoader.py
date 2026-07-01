from Monitor.Monitor import Monitor
from Visualizer.Loss.LossChart import LossChart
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

class ReportLoader:

    def __init__(self):
        self.monitor = None
        self.charts = []
        self.animations = []
        self.loss_chart = None

    def _load_metric_chart(self, metric_chart_dict):
        show = metric_chart_dict['show']

        if show is False:
            return None

        cut_first_n_chunks = metric_chart_dict['cut_first_n_chunks']
        per_net = metric_chart_dict['per_net']
        per_layer = metric_chart_dict['per_layer']
        filter = metric_chart_dict['filter']
        filter_attribute = metric_chart_dict['filter_attribute']

        if per_net is True:
            self.charts.append(PerNetMetricsChart(cut_first_n_chunks=cut_first_n_chunks,
                                                  chart_filter=filter,
                                                  filter_attribute=filter_attribute,
                                                  save_chart=True))

        if per_layer is True:
            self.charts.append(PerLayerMetricsChart(cut_first_n_chunks=cut_first_n_chunks,
                                                  chart_filter=filter,
                                                  filter_attribute=filter_attribute,
                                                  save_chart=True))

        return None

    def _load_trajectory_chart(self, trajectory_chart_dict):
        show = trajectory_chart_dict['show']

        if show is False:
            return None

        cut_first_n_chunks = trajectory_chart_dict['cut_first_n_chunks']
        per_net = trajectory_chart_dict['per_net']
        per_layer = trajectory_chart_dict['per_layer']

        if per_net is True:
            self.charts.append(PerNetTrajectoryChart(cut_first_n_chunks=cut_first_n_chunks,
                                                     save_chart=True))

        if per_layer is True:
            self.charts.append(PerLayerTrajectoryChart(cut_first_n_chunks=cut_first_n_chunks,
                                                       save_chart=True))

        return None

    def _load_heatmap_chart(self, heatmap_chart_dict):
        show = heatmap_chart_dict['show']

        if show is False:
            return None

        cut_first_n_chunks = heatmap_chart_dict['cut_first_n_chunks']
        per_net = heatmap_chart_dict['per_net']
        per_layer = heatmap_chart_dict['per_layer']
        kernel_bandwidth = heatmap_chart_dict['kernel_bandwidth']

        if per_net is True:
            self.charts.append(PerNetWeightsHeatMapChart(cut_first_n_chunks=cut_first_n_chunks,
                                                         kernel_bandwidth=kernel_bandwidth,
                                                         save_chart=True))

        if per_layer is True:
            self.charts.append(PerLayerWeightsHeatMapChart(cut_first_n_chunks=cut_first_n_chunks,
                                                           kernel_bandwidth=kernel_bandwidth,
                                                           save_chart=True))
        return None

    def _load_loss_chart(self, loss_chart_dict):
        show = loss_chart_dict['show']

        if show is False:
            return None

        self.loss_chart = True

        cut_first_n_chunks = loss_chart_dict['cut_first_n_chunks']
        filter = loss_chart_dict['filter']
        filter_attribute = loss_chart_dict['filter_attribute']

        self.loss_chart = LossChart(cut_first_n_chunks=cut_first_n_chunks,
                                     chart_filter=filter,
                                     filter_attribute=filter_attribute,
                                     errors=None,
                                     save_chart=True)

        return None

    def _load_norm_chart(self, norm_chart_dict):
        show = norm_chart_dict['show']

        if show is False:
            return None

        cut_first_n_chunks = norm_chart_dict['cut_first_n_chunks']
        per_net = norm_chart_dict['per_net']
        per_layer = norm_chart_dict['per_layer']

        if per_net is True:
            self.charts.append(PerNetNormsChart(cut_first_n_chunks=cut_first_n_chunks, save_chart=True))

        if per_layer is True:
            self.charts.append(PerLayerNormsChart(cut_first_n_chunks=cut_first_n_chunks, save_chart=True))

        return None

    def _load_heatmap_animation(self, heatmap_animation_dict):
        show = heatmap_animation_dict['show']

        if show is False:
            return None

        cut_first_n_chunks = heatmap_animation_dict['cut_first_n_chunks']
        per_net = heatmap_animation_dict['per_net']
        per_layer = heatmap_animation_dict['per_layer']
        kernel_bandwidth = heatmap_animation_dict['kernel_bandwidth']
        window_size = heatmap_animation_dict['window_size']

        if per_net is True:
            self.charts.append(PerNetWeightsHeatMapAnimation(cut_first_n_chunks=cut_first_n_chunks,
                                                             kernel_bandwidth=kernel_bandwidth,
                                                             window_size=window_size,
                                                             save_animation=True))

        if per_layer is True:
            self.charts.append(PerLayerWeightsHeatMapAnimation(cut_first_n_chunks=cut_first_n_chunks,
                                                               kernel_bandwidth=kernel_bandwidth,
                                                               window_size=window_size,
                                                               save_animation=True))
        return None

    def load_report(self, raport_dict):
        delta_t = raport_dict["delta_t"]

        charts_config = raport_dict["charts"]
        animations_config = raport_dict["animations"]

        loss_chart = charts_config["loss"]
        norm_chart = charts_config["norm"]
        trajectory_chart = charts_config["trajectory"]
        heatmap_chart = charts_config["heatmap"]
        metric_chart = charts_config["metric"]

        heatmap_animation = animations_config["heatmap"]

        self._load_norm_chart(norm_chart)
        self._load_heatmap_chart(heatmap_chart)
        self._load_loss_chart(loss_chart)
        self._load_trajectory_chart(trajectory_chart)
        self._load_metric_chart(metric_chart)
        self._load_heatmap_animation(heatmap_animation)

        return Monitor(delta_t=delta_t, charts=self.charts, animations=self.animations), self.loss_chart