from Config.Validator.report.HeatmapValidator import HeatmapValidator

class AnimationsValidator:

    def __init__(self):
        self.heatmap_validator = HeatmapValidator(type="animation")

    def validate_animations(self, animations_config, n_layers):
        try:
            heatmap = animations_config["heatmap"]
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

        return True