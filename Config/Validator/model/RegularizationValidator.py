class RegularizationValidator:

    def __init__(self):
        self.available_names = ["l1", "l2"]

    def _validate_name(self, name):
        if name is None:
            return None

        if name not in self.available_names:
            raise NameError("Invalid regularization name, use l1 or l2")

        if not isinstance(name, str):
            raise TypeError("Regularization name must be a string")

        return True

    def _validate_lambda(self, l):
        if l is None:
            return None

        if not isinstance(l, float):
            raise TypeError("lambda must be a float")
        if l <= 0:
            raise ValueError("lambda must be positive float")

        return True

    def validate_regularization(self, regularization_config):
        try:
            name = regularization_config["name"]
            name_valid = self._validate_name(name)
        except KeyError:
            raise KeyError("field name in regularization config not found")
        except NameError as e:
            raise NameError(str(e))
        except TypeError as e:
            raise TypeError(str(e))

        try:
            l = regularization_config["lambda"]
            l_valid = self._validate_lambda(l)
        except KeyError:
            raise KeyError("field lambda in regularization config not found")
        except TypeError as e:
            raise TypeError(str(e))
        except ValueError as e:
            raise ValueError(str(e))

        if name_valid is None and l_valid is None:
            return True

        if name_valid is not None and l_valid is None:
            raise NameError("regularization lambda can't be None if name is specified")

        if name_valid is None and l_valid is not None:
            raise NameError("regularization name can't be None if lambda is specified")

        return True