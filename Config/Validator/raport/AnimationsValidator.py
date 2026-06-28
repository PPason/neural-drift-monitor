from Config.Validator.raport.HeatmapValidator import HeatmapValidator

class AnimationsValidator:

    def __init__(self):
        self.heatmap_validator = HeatmapValidator()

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

        if cut_first_n_chunks < 1:
            raise ValueError("cut_first_n_chunks has to be a positive integer")

        return True

    def _validate_kernel_bandwidth(self, kernel_bandwidth):
        if kernel_bandwidth is None:
            raise TypeError("kernel_bandwidth cannot be None")

        if not isinstance(kernel_bandwidth, float):
            raise TypeError("kernel_bandwidth must be a float")

        if kernel_bandwidth <= 0 or kernel_bandwidth >= 1:
            raise ValueError("kernel_bandwidth must be positive float between 0 and 1")

        return True

    def validate_animations(self, animations_config):
        try:
            heatmap = animations_config["heatmap"]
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