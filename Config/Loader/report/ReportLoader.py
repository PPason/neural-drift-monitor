from Monitor.Monitor import Monitor
from PostHocDetector.EMADetector import EMADetector
from PostHocDetector.VelocityDetector import VelocityDetector
from Visualizer.Loss.LossChart import LossChart
from Visualizer.direction_trajectory.PerLayerDirectionTrajectoryChart import PerLayerDirectionTrajectoryChart
from Visualizer.direction_trajectory.PerNetDirectionTrajectoryChart import PerNetDirectionTrajectoryChart
from Visualizer.kde.heatmap.PerLayerWeightsHeatmapAnimation import PerLayerWeightsHeatMapAnimation
from Visualizer.kde.heatmap.PerLayerWeightsHeatmapChart import PerLayerWeightsHeatMapChart
from Visualizer.kde.heatmap.PerNetWeightsHeatMapAnimation import PerNetWeightsHeatMapAnimation
from Visualizer.kde.heatmap.PerNetWeightsHeatmapChart import PerNetWeightsHeatMapChart
from Visualizer.metrics.PerLayerMetricsChart import PerLayerMetricsChart
from Visualizer.metrics.PerNetMetricsChart import PerNetMetricsChart
from Visualizer.trajectory.PerLayerTrajectoryChart import PerLayerTrajectoryChart
from Visualizer.trajectory.PerNetTrajectoryChart import PerNetTrajectoryChart

class ReportLoader:

    def __init__(self):
        self.monitor = None
        self.charts = []
        self.animations = []
        self.loss_chart = None
        self.detector = None
        self.quantifier_windows = []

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
        every_nth = trajectory_chart_dict['every_nth']
        type = trajectory_chart_dict['type']

        if per_net is True:
            self.charts.append(PerNetTrajectoryChart(cut_first_n_chunks=cut_first_n_chunks,
                                                     every_nth=every_nth,
                                                     type=type,
                                                     save_chart=True))

        if per_layer is True:
            self.charts.append(PerLayerTrajectoryChart(cut_first_n_chunks=cut_first_n_chunks,
                                                       every_nth=every_nth,
                                                       type=type,
                                                       save_chart=True))

        return None

    def _load_direction_trajectory_chart(self, direction_trajectory_chart_dict):
        show = direction_trajectory_chart_dict['show']

        if show is False:
            return None

        cut_first_n_chunks = direction_trajectory_chart_dict['cut_first_n_chunks']
        per_net = direction_trajectory_chart_dict['per_net']
        per_layer = direction_trajectory_chart_dict['per_layer']
        every_nth = direction_trajectory_chart_dict['every_nth']

        if per_net is True:
            self.charts.append(PerNetDirectionTrajectoryChart(cut_first_n_chunks=cut_first_n_chunks,
                                                     every_nth=every_nth,
                                                     save_chart=True))

        if per_layer is True:
            self.charts.append(PerLayerDirectionTrajectoryChart(cut_first_n_chunks=cut_first_n_chunks,
                                                       every_nth=every_nth,
                                                       save_chart=True))

        return None

    def _load_heatmap_chart(self, heatmap_chart_dict):
        show = heatmap_chart_dict['show']

        if show is False:
            return None

        per_net = heatmap_chart_dict['per_net']
        per_layer = heatmap_chart_dict['per_layer']

        if per_net is True:
            kernel_bandwidth = heatmap_chart_dict['kernel_bandwidth']
            self.charts.append(PerNetWeightsHeatMapChart(kernel_bandwidth=kernel_bandwidth,
                                                         save_chart=True))

        if per_layer is True:
            kernel_bandwidth = heatmap_chart_dict['kernel_bandwidth_layers']
            self.charts.append(PerLayerWeightsHeatMapChart(kernel_bandwidth=kernel_bandwidth,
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
                                     losses=None,
                                     save_chart=True)

        return None

    def _load_heatmap_animation(self, heatmap_animation_dict):
        show = heatmap_animation_dict['show']

        if show is False:
            return None

        per_net = heatmap_animation_dict['per_net']
        per_layer = heatmap_animation_dict['per_layer']
        window_size = heatmap_animation_dict['window_size']

        if per_net is True:
            kernel_bandwidth = heatmap_animation_dict['kernel_bandwidth']
            self.animations.append(PerNetWeightsHeatMapAnimation(kernel_bandwidth=kernel_bandwidth,
                                                                 window_size=window_size,
                                                                 save_animation=True))

        if per_layer is True:
            kernel_bandwidth = heatmap_animation_dict['kernel_bandwidth_layers']
            self.animations.append(PerLayerWeightsHeatMapAnimation(kernel_bandwidth=kernel_bandwidth,
                                                                   window_size=window_size,
                                                                   save_animation=True))
        return None

    def _load_detector(self, detector_dict):
        type = detector_dict['type']
        grace_period = detector_dict['grace_period']
        min_length = detector_dict['min_length']
        threshold = detector_dict['threshold']
        detection_moment = detector_dict['detection_moment']

        match type:
            case "velocity":
                self.detector = VelocityDetector(threshold=threshold, min_length=min_length, grace_period=grace_period, detection_moment=detection_moment)
            case "ema":
                self.detector = EMADetector(threshold=threshold, grace_period=grace_period, min_length=min_length, detection_moment=detection_moment)

        return None

    def _load_quantifier(self, quantifier_dict):
        window_size_magnitude = quantifier_dict['window_size_magnitude']
        window_size_angle = quantifier_dict['window_size_angle']

        self.quantifier_windows = [window_size_magnitude, window_size_angle]

    def load_report(self, raport_dict):
        delta_t = raport_dict["delta_t"]

        charts_config = raport_dict["charts"]
        animations_config = raport_dict["animations"]

        loss_chart = charts_config["loss"]
        trajectory_chart = charts_config["trajectory"]
        heatmap_chart = charts_config["heatmap"]
        metric_chart = charts_config["metric"]
        direction_trajectory_chart = charts_config["direction_trajectory"]

        heatmap_animation = animations_config["heatmap"]

        detector = raport_dict["detector"]

        quantifier = raport_dict["quantifier"]

        self._load_heatmap_chart(heatmap_chart)
        self._load_loss_chart(loss_chart)
        self._load_trajectory_chart(trajectory_chart)
        self._load_metric_chart(metric_chart)
        self._load_direction_trajectory_chart(direction_trajectory_chart)
        self._load_heatmap_animation(heatmap_animation)
        self._load_detector(detector)
        self._load_quantifier(quantifier)

        return Monitor(delta_t=delta_t, charts=self.charts, animations=self.animations), self.loss_chart, self.detector, self.quantifier_windows