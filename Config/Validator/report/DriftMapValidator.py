class DriftMapValidator:

    def __init__(self):
        self.available_kernels = ["silverman", "scott"]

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

    def _validate_kernel_bandwidth(self, kernel_bandwidth):
        if kernel_bandwidth is None:
            raise TypeError("kernel_bandwidth cannot be None")

        if not isinstance(kernel_bandwidth, str) and not isinstance(kernel_bandwidth, float):
            raise TypeError("kernel_bandwidth has to be string or float")

        if isinstance(kernel_bandwidth, str):
            if kernel_bandwidth not in self.available_kernels:
                raise ValueError("kernel_bandwidth has to be 'silverman' or 'scott'")

        if isinstance(kernel_bandwidth, float):
            if kernel_bandwidth <= 0:
                raise ValueError("kernel_bandwidth has to be positive float")

        return True

    def _validate_window_size(self, window_size, n_layers):
        if window_size is None:
            raise TypeError("window_size cannot be None")

        if not isinstance(window_size, list):
            raise TypeError("window_size has to be a list")

        if not n_layers + 1 == len(window_size):
            raise ValueError("n_layers has to be equal to len(window_size)")

        for i in window_size:
            if not isinstance(i, int):
                raise TypeError("window_size element has to be int")

            if isinstance(i, int):
                if i <= 0:
                    raise ValueError("window_size element has to be integer float")

        return True

    def _validate_step_size(self, step_size):
        if step_size is None:
            raise TypeError("step_size cannot be None")

        if not isinstance(step_size, int):
            raise TypeError("step_size must be a positive int")

        if step_size <= 0:
            raise ValueError("step_size must be positive int")

        return True

    def _validate_kernel_bandwidth_layers(self, kernel_bandwidth_layers, n_layers):
        if kernel_bandwidth_layers is None:
            raise TypeError("kernel_bandwidth_layers cannot be None")

        if not isinstance(kernel_bandwidth_layers, list):
            raise TypeError("kernel_bandwidth_layers has to be a list")

        if not n_layers + 1 == len(kernel_bandwidth_layers):
            raise ValueError("n_layers has to be equal to len(kernel_bandwidth_layers)")

        for i in kernel_bandwidth_layers:
            if not isinstance(i, str) and not isinstance(i, float):
                raise TypeError("kernel_bandwidth_layers element has to be string or float")

            if isinstance(i, str):
                if i not in self.available_kernels:
                    raise ValueError("kernel_bandwidth_layers element has to be 'silverman' or 'scott'")

            if isinstance(i, float):
                if i <= 0:
                    raise ValueError("kernel_bandwidth_layers element has to be positive float")

        return True

    def validate_drift_map(self, drift_map_config, n_layers):
        try:
            show = drift_map_config["show"]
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
            per_net = drift_map_config["per_net"]
            self._validate_per_net(per_net)
        except KeyError:
            raise KeyError("field per_net is missing")
        except TypeError as e:
            raise TypeError(str(e))
        except ValueError as e:
            raise ValueError(str(e))

        try:
            per_layer = drift_map_config["per_layer"]
            self._validate_per_layer(per_layer)
        except KeyError:
            raise KeyError("field per_layer is missing")
        except TypeError as e:
            raise TypeError(str(e))
        except ValueError as e:
            raise ValueError(str(e))

        try:
            window_size = drift_map_config["window_size"]
            self._validate_window_size(window_size)
        except KeyError:
            raise KeyError("field window_size is missing")
        except TypeError as e:
            raise TypeError(str(e))
        except ValueError as e:
            raise ValueError(str(e))

        try:
            step_size = drift_map_config["step_size"]
            self._validate_step_size(step_size)
        except KeyError:
            raise KeyError("field step_size is missing")
        except TypeError as e:
            raise TypeError(str(e))
        except ValueError as e:
            raise ValueError(str(e))

        try:
            kernel_bandwidth = drift_map_config["kernel_bandwidth"]
            self._validate_kernel_bandwidth(kernel_bandwidth)
        except KeyError:
            raise KeyError("field kernel_bandwidth is missing")
        except TypeError as e:
            raise TypeError(str(e))
        except ValueError as e:
            raise ValueError(str(e))

        if per_layer is True:

            try:
                kernel_bandwidth_layers = drift_map_config["kernel_bandwidth_layers"]
                self._validate_kernel_bandwidth_layers(kernel_bandwidth_layers, n_layers)
            except KeyError:
                raise KeyError("field kernel_bandwidth_layers is missing")
            except TypeError as e:
                raise TypeError(str(e))
            except ValueError as e:
                raise ValueError(str(e))

        return True