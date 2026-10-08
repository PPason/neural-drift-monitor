class QuantifierValidator:

    def _validate_window_size_magnitude(self, window_size_magnitude):
        if window_size_magnitude is None:
            raise TypeError("window_size_magnitude cannot be None")

        if not isinstance(window_size_magnitude, int):
            raise TypeError("window_size_magnitude must be a positive int")

        if window_size_magnitude <= 0:
            raise ValueError("window_size_magnitude must be positive int")

        return True

    def validate_quantifier(self, quantifier_config):
        try:
            window_size_magnitude = quantifier_config["window_size_magnitude"]
            self._validate_window_size_magnitude(window_size_magnitude)
        except KeyError:
            raise KeyError("field window_size_magnitude is missing")
        except TypeError as e:
            raise TypeError(str(e))
        except ValueError as e:
            raise ValueError(str(e))

        return True