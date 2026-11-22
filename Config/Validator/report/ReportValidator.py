from Config.Validator.report.AnimationsValidator import AnimationsValidator
from Config.Validator.report.ChartsValidator import ChartsValidator
from Config.Validator.report.DetectorValidator import DetectorValidator
from Config.Validator.report.QuantifierValidator import QuantifierValidator

class ReportValidator:

    def __init__(self):
        self.animations_validator = AnimationsValidator()
        self.charts_validator = ChartsValidator()
        self.detector_validator = DetectorValidator()
        self.quantifier_validator = QuantifierValidator()
        self.available_types = ["weights", "biases", "weights_and_biases"]

    def _validate_delta_t_(self, delta_t):
        if not isinstance(delta_t, int):
            raise ValueError("delta_t has to be a positive integer")

        if delta_t < 1:
            raise ValueError("delta_t has to be a positive integer")

        return True

    def _validate_analysis_type(self, analysis_type):
        if not isinstance(analysis_type, str):
            raise ValueError("analysis_type has to be a string, one of 'weights', 'biases', or 'weights_and_biases'")

        if not analysis_type in self.available_types:
            raise ValueError("analysis_type has to be one of 'weights', 'biases', or 'weights_and_biases'")

        return True

    def _validate_initial_fit(self, initial_fit):
        if not isinstance(initial_fit, int):
            raise ValueError("initial_fit has to be a non-negative integer")

        if initial_fit < 0:
            raise ValueError("initial_fit has to be a non-negative integer")

        return True

    def validate_report(self, raport_config, n_layers):
        # =========================================================
        # analysis_type
        # =========================================================

        try:
            analysis_type = raport_config['analysis_type']
            self._validate_analysis_type(analysis_type)
        except KeyError:
            raise KeyError("field analysis_type is missing")
        except ValueError as e:
            raise ValueError(str(e))

        # =========================================================
        # initial_fit
        # =========================================================

        try:
            initial_fit = raport_config['initial_fit']
            self._validate_initial_fit(initial_fit)
        except KeyError:
            raise KeyError("field initial_fit is missing")
        except ValueError as e:
            raise ValueError(str(e))

        # =========================================================
        # delta_t
        # =========================================================

        try:
            delta_t = raport_config['delta_t']
            self._validate_delta_t_(delta_t)
        except KeyError:
            raise KeyError("field delta_t is missing")
        except ValueError as e:
            raise ValueError(str(e))

        # =========================================================
        # charts
        # =========================================================

        try:
            charts = raport_config['charts']
        except KeyError:
            raise KeyError("field charts is missing")

        try:
            self.charts_validator.validate_charts(charts, n_layers)
        except KeyError as e:
            raise KeyError(str(e))
        except ValueError as e:
            raise ValueError(str(e))
        except TypeError as e:
            raise TypeError(str(e))

        # =========================================================
        # animations
        # =========================================================

        try:
            animations = raport_config['animations']
        except KeyError:
            raise KeyError("field animations is missing")

        try:
            self.animations_validator.validate_animations(animations, n_layers)
        except KeyError as e:
            raise KeyError(str(e))
        except ValueError as e:
            raise ValueError(str(e))
        except TypeError as e:
            raise TypeError(str(e))


        # =========================================================
        # detector
        # =========================================================

        try:
            detector = raport_config['detector']
        except KeyError:
            raise KeyError("field detector is missing")

        try:
            self.detector_validator.validate_detector(detector)
        except KeyError as e:
            raise KeyError(str(e))
        except ValueError as e:
            raise ValueError(str(e))
        except TypeError as e:
            raise TypeError(str(e))

        # =========================================================
        # quantifier
        # =========================================================

        try:
            quantifier = raport_config['quantifier']
        except KeyError:
            raise KeyError("field quantifier is missing")

        try:
            self.quantifier_validator.validate_quantifier(quantifier, n_layers)
        except KeyError as e:
            raise KeyError(str(e))
        except ValueError as e:
            raise ValueError(str(e))
        except TypeError as e:
            raise TypeError(str(e))

        return True