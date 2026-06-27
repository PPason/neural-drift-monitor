from nn.regularization.Empty import Empty
from nn.regularization.Lasso import Lasso
from nn.regularization.Ridge import Ridge

class RegularizationLoader:

    def __init__(self):
        self.available_names = ["l1", "l2"]

    def _load_name(self, name):
        if name is None:
            return None

        if name not in self.available_names:
            raise NameError("Invalid regularization name, use l1 or l2")

        if not isinstance(name, str):
            raise TypeError("Regularization name must be a string")

        return name

    def _load_lambda(self, l):
        if l is None:
            return None

        if not isinstance(l, float):
            raise TypeError("lambda must be a float")
        if l <= 0:
            raise ValueError("lambda must be positive float")

        return l

    def load_regularization(self, regularization_config):
        try:
            name = regularization_config["name"]
            name = self._load_name(name)
        except KeyError:
            raise KeyError("name field in regularization config not found")
        except NameError as e:
            raise NameError(str(e))
        except TypeError as e:
            raise TypeError(str(e))

        try:
            l = regularization_config["lambda"]
            l = self._load_lambda(l)
        except KeyError:
            raise KeyError("name lambda in regularization config not found")
        except TypeError as e:
            raise TypeError(str(e))
        except ValueError as e:
            raise ValueError(str(e))

        if name is None and l is None:
            self.load_default_regularization()

        match name:
            case "l1":
                return Lasso(l=l)
            case "l2":
                return Ridge(l=l)

        return None

    def load_default_regularization(self):
        print("Default regularization (None) will be used")
        return Empty()