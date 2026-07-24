class DetectorValidator:

    def __init__(self):
        self.available_types = ["velocity", "ema"]
        self.available_detection_moments = ["start", "middle", "max"]

    def _validate_detection_moment(self, detection_moment):
        if detection_moment is None:
            raise TypeError("detection_moment cannot be None")

        if not isinstance(detection_moment, str):
            raise TypeError("detection_moment must be a string")

        if detection_moment not in self.available_detection_moments:
            raise ValueError("detection_moment must be one of {}".format(self.available_detection_moments))

    def _validate_grace_period(self, grace_period):
        if grace_period is None:
            raise TypeError("grace_period cannot be None")

        if not isinstance(grace_period, int):
            raise ValueError("grace_period has to be a positive integer")

        if grace_period < 0:
            raise ValueError("grace_period must be non-negative integer")

        return True

    def _validate_min_length(self, min_length):
        if min_length is None:
            raise TypeError("min_length cannot be None")

        if not isinstance(min_length, int) and not isinstance(min_length, str):
            raise ValueError("min_length has to be a positive integer or string ('auto')")

        if isinstance(min_length, int):
            if min_length < 0:
                raise ValueError("min_length has to be a positive integer or string ('auto')")

        if isinstance(min_length, str):
            if min_length != "auto":
                raise ValueError("min_length has to be a positive integer or string ('auto')")

        return True

    def _validate_threshold(self, threshold):
        if threshold is None:
            raise TypeError("threshold cannot be None")

        if not isinstance(threshold, float) and not isinstance(threshold, str):
            raise ValueError("threshold has to be a float or string ('auto')")

        if isinstance(threshold, str):
            if threshold != "auto":
                raise ValueError("threshold has to be a float or string ('auto')")

        return True

    def _validate_type(self, type):
        if type is None:
            raise TypeError("type cannot be None")

        if not isinstance(type, str):
            raise ValueError("type has to be a string")

        if type not in self.available_types:
            raise ValueError("type has to be one of the following: " + ", ".join(self.available_types))

        return True

    def validate_detector(self, detector_config):
        try:
            min_length = detector_config["min_length"]
            self._validate_min_length(min_length)
        except KeyError:
            raise KeyError("field min_length is missing")
        except TypeError as e:
            raise TypeError(str(e))
        except ValueError as e:
            raise ValueError(str(e))

        try:
            threshold = detector_config["threshold"]
            self._validate_threshold(threshold)
        except KeyError:
            raise KeyError("field threshold is missing")
        except TypeError as e:
            raise TypeError(str(e))
        except ValueError as e:
            raise ValueError(str(e))

        if isinstance(threshold, str) and not isinstance(min_length, str):
            raise ValueError("threshold and min_length both have to be 'auto' or numbers")

        if not isinstance(threshold, str) and isinstance(min_length, str):
            raise ValueError("threshold ant min_length both have to be 'auto' or numbers")

        try:
            type = detector_config["type"]
            self._validate_type(type)
        except KeyError:
            raise KeyError("field type is missing")
        except TypeError as e:
            raise TypeError(str(e))
        except ValueError as e:
            raise ValueError(str(e))

        try:
            grace_period = detector_config["grace_period"]
            self._validate_grace_period(grace_period)
        except KeyError:
            raise KeyError("field grace_period is missing")
        except TypeError as e:
            raise TypeError(str(e))
        except ValueError as e:
            raise ValueError(str(e))

        try:
            detection_moment = detector_config["detection_moment"]
            self._validate_detection_moment(detection_moment)
        except KeyError:
            raise KeyError("field detection_moment is missing")
        except TypeError as e:
            raise TypeError(str(e))
        except ValueError as e:
            raise ValueError(str(e))

        return True