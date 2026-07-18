from Config.Validator.model.BatchSizeValidator import BatchSizeValidator
from Config.Validator.model.LayersValidator import LayersValidator
from Config.Validator.model.OptimizerValidator import OptimizerValidator
from Config.Validator.model.RandomStateValidator import RandomStateValidator
from Config.Validator.model.RegularizationValidator import RegularizationValidator

class ModelValidator:

    def __init__(self):
        self.model = None
        self.batch_size_validator = BatchSizeValidator()
        self.random_state_validator = RandomStateValidator()
        self.regularization_validator = RegularizationValidator()
        self.optimizer_validator = OptimizerValidator()
        self.layers_validator = LayersValidator()

    def validate_model(self, model_config):
        # =========================================================
        # batch_size
        # =========================================================

        try:
            batch_size = model_config["batch_size"]
            self.batch_size_validator.validate_batch_size(batch_size)
        except KeyError as e:
            raise KeyError(str(e))
        except TypeError as e:
            raise TypeError(str(e))
        except ValueError as e:
            raise ValueError(str(e))

        # =========================================================
        # random_state
        # =========================================================

        try:
            random_state = model_config["random_state"]
            self.random_state_validator.validate_random_state(random_state)
        except KeyError as e:
            raise KeyError(str(e))
        except TypeError as e:
            raise TypeError(str(e))
        except ValueError as e:
            raise ValueError(str(e))

        # =========================================================
        # regularization
        # =========================================================

        try:
            regularization = model_config["regularization"]
        except KeyError:
            raise KeyError("regularization is missing")

        try:
            self.regularization_validator.validate_regularization(regularization)
        except KeyError as e:
            raise KeyError(str(e))
        except TypeError as e:
            raise TypeError(str(e))
        except ValueError as e:
            raise ValueError(str(e))
        except NameError as e:
            raise NameError(str(e))

        # =========================================================
        # optimizer
        # =========================================================

        try:
            optimizer = model_config["optimizer"]
        except KeyError:
            raise KeyError("optimizer is missing")

        try:
            self.optimizer_validator.validate_optimizer(optimizer)
        except KeyError as e:
            raise KeyError(str(e))
        except TypeError as e:
            raise TypeError(str(e))
        except ValueError as e:
            raise ValueError(str(e))
        except NameError as e:
            raise NameError(str(e))

        # =========================================================
        # layers
        # =========================================================

        try:
            layers = model_config["layers"]
        except KeyError:
            raise KeyError("layers are missing")

        try:
            self.layers_validator.validate_layers(layers)
        except KeyError as e:
            raise KeyError(str(e))
        except TypeError as e:
            raise TypeError(str(e))
        except ValueError as e:
            raise ValueError(str(e))
        except NameError as e:
            raise NameError(str(e))

        return len(layers)