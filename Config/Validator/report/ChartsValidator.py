from Config.Validator.report.DiretcionTrajectoryValidator import DirectionTrajectoryValidator
from Config.Validator.report.DriftMapValidator import DriftMapValidator
from Config.Validator.report.HeatmapValidator import HeatmapValidator
from Config.Validator.report.LossValidator import LossValidator
from Config.Validator.report.MetricValidator import MetricValidator
from Config.Validator.report.SpecialTrajectoryValidator import SpecialTrajectoryValidator
from Config.Validator.report.TrajectoryValidator import TrajectoryValidator

class ChartsValidator:

    def __init__(self):
        self.heatmap_validator = HeatmapValidator(type="chart")
        self.metric_validator = MetricValidator()
        self.loss_validator = LossValidator()
        self.trajectory_validator = TrajectoryValidator()
        self.direction_trajectory_validator = DirectionTrajectoryValidator()
        self.special_trajectory_validator = SpecialTrajectoryValidator()
        self.drift_map_validator = DriftMapValidator()

    def validate_charts(self, charts_config, n_layers):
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
           self.heatmap_validator.validate_heatmap(heatmap, n_layers)
       except KeyError as e:
           raise KeyError(str(e))
       except TypeError as e:
           raise TypeError(str(e))
       except ValueError as e:
           raise ValueError(str(e))

       try:
           direction_trajectory = charts_config["direction_trajectory"]
       except KeyError:
           raise KeyError("direction_trajectory field not found")

       try:
           self.direction_trajectory_validator.validate_direction_trajectory(direction_trajectory)
       except KeyError as e:
           raise KeyError(str(e))
       except TypeError as e:
           raise TypeError(str(e))
       except ValueError as e:
           raise ValueError(str(e))

       try:
           special_trajectory = charts_config["special_trajectory"]
       except KeyError:
           raise KeyError("special_trajectory field not found")

       try:
           self.special_trajectory_validator.validate_special_trajectory(special_trajectory)
       except KeyError as e:
           raise KeyError(str(e))
       except TypeError as e:
           raise TypeError(str(e))
       except ValueError as e:
           raise ValueError(str(e))

       try:
           drift_map = charts_config["drift_map"]
       except KeyError:
           raise KeyError("drift_map field not found")

       try:
           self.drift_map_validator.validate_drift_map(drift_map, n_layers)
       except KeyError as e:
           raise KeyError(str(e))
       except TypeError as e:
           raise TypeError(str(e))
       except ValueError as e:
           raise ValueError(str(e))

       return True