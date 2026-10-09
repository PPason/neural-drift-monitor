class QuantifierValidator:

    def __init__(self):
        self.available_kernels = ["silverman", "scott"]

    def _validate_window_size(self, window_size):
        if window_size is None:
            raise TypeError("window_size cannot be None")

        if not isinstance(window_size, int):
            raise TypeError("window_size must be a positive int")

        if window_size <= 0:
            raise ValueError("window_size must be positive int")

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

    def validate_quantifier(self, quantifier_config, n_layers):
        try:
            window_size = quantifier_config["window_size"]
            self._validate_window_size(window_size)
        except KeyError:
            raise KeyError("field window_size is missing")
        except TypeError as e:
            raise TypeError(str(e))
        except ValueError as e:
            raise ValueError(str(e))

        try:
            kernel_bandwidth = quantifier_config["kernel_bandwidth"]
            self._validate_kernel_bandwidth(kernel_bandwidth)
        except KeyError:
            raise KeyError("field kernel_bandwidth is missing")
        except TypeError as e:
            raise TypeError(str(e))
        except ValueError as e:
            raise ValueError(str(e))


        try:
            kernel_bandwidth_layers = quantifier_config["kernel_bandwidth_layers"]
            self._validate_kernel_bandwidth_layers(kernel_bandwidth_layers, n_layers)
        except KeyError:
            raise KeyError("field kernel_bandwidth_layers is missing")
        except TypeError as e:
            raise TypeError(str(e))
        except ValueError as e:
            raise ValueError(str(e))

        return True