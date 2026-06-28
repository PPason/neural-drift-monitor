from Config.Validator.raport.HeatmapValidator import HeatmapValidator
from Config.Validator.raport.LossValidator import LossValidator
from Config.Validator.raport.MetricValidator import MetricValidator
from Config.Validator.raport.NormValidator import NormValidator
from Config.Validator.raport.TrajectoryValidator import TrajectoryValidator

class ChartsValidator:

    def __init__(self):
        self.norm_validator = NormValidator()
        self.heatmap_validator = HeatmapValidator()
        self.metric_validator = MetricValidator()
        self.loss_validator = LossValidator()
        self.trajectory_validator = TrajectoryValidator()

    def _validate_show(self, show):
        if show is None:
            raise TypeError("Batch size cannot be None")

        if not isinstance(show, bool):
            raise ValueError("show has to true/false")

        return True

    def _validate_per_net(self, per_net):
        if per_net is None:
            raise TypeError("per_net cannot be None")

        if not isinstance(per_net, bool):
            raise ValueError("per_net has to true/false")

        return True

    def _validate_per_layer(self, per_layer):
        if per_layer is None:
            raise TypeError("per_layer cannot be None")

        if not isinstance(per_layer, bool):
            raise ValueError("per_layer has to true/false")

        return True

    def _validate_cut_first_n_chunks(self, cut_first_n_chunks):
        if cut_first_n_chunks is None:
            return True

        if not isinstance(cut_first_n_chunks, int):
            raise ValueError("cut_first_n_chunks has to be a positive integer")

        if cut_first_n_chunks < 0:
            raise ValueError("cut_first_n_chunks must be non-negative integer")

        return True

    def _validate_filter(self, filter):
        if filter is None:
            return True

        if filter not in self.available_filters:
            raise ValueError("Invalid filter, use gaussian or median")

        return True

    def _validate_filter_attribute(self, filter_attribute):
        if filter_attribute is None:
            return True

        if not isinstance(filter_attribute, float):
            raise TypeError("filter_attribute must be a float")

        if filter_attribute <= 0:
            raise ValueError("filter_attribute must be positive float")

        return True

    def _validate_kernel_bandwidth(self, kernel_bandwidth):
        if kernel_bandwidth is None:
            raise TypeError("kernel_bandwidth cannot be None")

        if not isinstance(kernel_bandwidth, float):
            raise TypeError("kernel_bandwidth must be a float")

        if kernel_bandwidth <= 0 or kernel_bandwidth >= 1:
            raise ValueError("kernel_bandwidth must be positive float between 0 and 1")

        return True

    def validate_charts(self, charts_config):
       try:
           norm = charts_config["norm"]
       except KeyError:
           raise KeyError("norm field not found")

       try:
           self.norm_validator.validate_norm(norm)
       except KeyError as e:
            raise KeyError(str(e))
       except TypeError as e:
           raise TypeError(str(e))
       except ValueError as e:
           raise ValueError(str(e))

       try:
           trajectory = charts_config["trajectory"]
       except KeyError:
           raise KeyError("trajectory field not found")

       try:
           self.trajectory_validator.validate_trajectory(trajectory)
       except KeyError as e:
           raise KeyError(str(e))
       except TypeError as e:
           raise TypeError(str(e))
       except ValueError as e:
           raise ValueError(str(e))

       try:
           metric = charts_config["metric"]
       except KeyError:
           raise KeyError("metric field not found")

       try:
           self.metric_validator.validate_metric(metric)
       except KeyError as e:
           raise KeyError(str(e))
       except TypeError as e:
           raise TypeError(str(e))
       except ValueError as e:
           raise ValueError(str(e))

       try:
           loss = charts_config["loss"]
       except KeyError:
           raise KeyError("loss field not found")

       try:
           self.loss_validator.validate_loss(loss)
       except KeyError as e:
           raise KeyError(str(e))
       except TypeError as e:
           raise TypeError(str(e))
       except ValueError as e:
           raise ValueError(str(e))

       try:
           heatmap = charts_config["heatmap"]
       except KeyError:
           raise KeyError("heatmap field not found")

       try:
           self.heatmap_validator.validate_heatmap(heatmap)
       except KeyError as e:
           raise KeyError(str(e))
       except TypeError as e:
           raise TypeError(str(e))
       except ValueError as e:
           raise ValueError(str(e))

       return True