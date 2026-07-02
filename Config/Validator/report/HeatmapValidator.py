class HeatmapValidator:

    def __init__(self, type):
        self.type = type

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
            raise TypeError("cut_first_n_chunks cannot be None")

        if not isinstance(cut_first_n_chunks, int):
            raise ValueError("cut_first_n_chunks has to be a positive integer")

        if cut_first_n_chunks < 0:
            raise ValueError("cut_first_n_chunks must be non-negative integer")

        return True

    def _validate_kernel_bandwidth(self, kernel_bandwidth):
        if kernel_bandwidth is None:
            raise TypeError("kernel_bandwidth cannot be None")

        if not (isinstance(kernel_bandwidth, float) or isinstance(kernel_bandwidth, str)):
            raise TypeError("kernel_bandwidth must be a float or 'auto' string")

        if isinstance(kernel_bandwidth, float):
            if kernel_bandwidth <= 0:
                raise ValueError("kernel_bandwidth must be positive float")

        if isinstance(kernel_bandwidth, str):
            if kernel_bandwidth != "auto":
                raise ValueError("kernel_bandwidth must be 'auto' string or positive float")

        return True

    def _validate_window_size(self, window_size):
        if window_size is None:
            raise TypeError("window_size cannot be None")

        if not isinstance(window_size, int):
            raise TypeError("window_size must be a positive int")

        if window_size <= 0:
            raise ValueError("window_size must be positive int")

        return True

    def validate_heatmap(self, heatmap_config):
        try:
            show = heatmap_config["show"]
            self._validate_show(show)
        except KeyError:
            raise KeyError("field show is missing")
        except TypeError as e:
            raise TypeError(str(e))
        except ValueError as e:
            raise ValueError(str(e))

        if show is False:
            return True

        try:
            cut_first_n_chunks = heatmap_config["cut_first_n_chunks"]
            self._validate_cut_first_n_chunks(cut_first_n_chunks)
        except KeyError:
            raise KeyError("field cut_first_n_chunks is missing")
        except ValueError as e:
            raise ValueError(str(e))
        except TypeError as e:
            raise TypeError(str(e))

        try:
            per_net = heatmap_config["per_net"]
            self._validate_per_net(per_net)
        except KeyError:
            raise KeyError("field per_net is missing")
        except TypeError as e:
            raise TypeError(str(e))
        except ValueError as e:
            raise ValueError(str(e))

        try:
            per_layer = heatmap_config["per_layer"]
            self._validate_per_layer(per_layer)
        except KeyError:
            raise KeyError("field per_layer is missing")
        except TypeError as e:
            raise TypeError(str(e))
        except ValueError as e:
            raise ValueError(str(e))

        try:
            kernel_bandwidth = heatmap_config["kernel_bandwidth"]
            self._validate_kernel_bandwidth(kernel_bandwidth)
        except KeyError:
            raise KeyError("field kernel_bandwidth is missing")
        except TypeError as e:
            raise TypeError(str(e))
        except ValueError as e:
            raise ValueError(str(e))

        if self.type == "animation":
            try:
                window_size = heatmap_config["window_size"]
                self._validate_window_size(window_size)
            except KeyError:
                raise KeyError("field window_size is missing")
            except TypeError as e:
                raise TypeError(str(e))
            except ValueError as e:
                raise ValueError(str(e))

        return True