from Config.Validator.report.HeatmapValidator import HeatmapValidator
from Config.Validator.report.LossValidator import LossValidator
from Config.Validator.report.MetricValidator import MetricValidator
from Config.Validator.report.NormValidator import NormValidator
from Config.Validator.report.TrajectoryValidator import TrajectoryValidator

class ChartsValidator:

    def __init__(self):
        self.norm_validator = NormValidator()
        self.heatmap_validator = HeatmapValidator(type="chart")
        self.metric_validator = MetricValidator()
        self.loss_validator = LossValidator()
        self.trajectory_validator = TrajectoryValidator()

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