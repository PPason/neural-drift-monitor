from nn.optimizer.AdaGrad import AdaGrad
from nn.optimizer.Adam import Adam
from nn.optimizer.AdamW import AdamW
from nn.optimizer.GradientDescent import GradientDescent
from nn.optimizer.GradientDescentMomentum import GradientDescentMomentum
from nn.optimizer.RMSprop import RMSprop

class OptimizerLoader:

    def __init__(self):
        self.available_names = ["adam", "adamw", "gd", "gdm", "rmsprop", "adagrad"]
        self.beta1_requiring = ["gdm", "rmsprop"]
        self.beta1_and_beta2_requiring = ["adam", "adamw"]

    def _load_name(self, name):
        if name not in self.available_names:
            raise ValueError("Invalid optimizer name, use adam, adamw, gd, gdm, rmsprop or adagrad")

        if not isinstance(name, str):
            raise TypeError("name must be a string")

        return name

    def _load_lr(self, lr):
        if not isinstance(lr, float):
            raise TypeError("lambda must be a float")
        if lr <= 0:
            raise ValueError("lambda must be positive")

        return float(lr)

    def _load_beta(self, beta, n):
        if not isinstance(beta, float):
            raise TypeError(f"beta{n} must be a float")
        if beta <= 0:
            raise ValueError(f"beta{n} must be positive")

        return float(beta)

    def _load_wd(self, wd):
        if not isinstance(wd, float):
            raise TypeError(f"wd must be a float")
        if wd <= 0:
            raise ValueError(f"wd must be positive")

        return float(wd)

    def load_optimizer(self, optimizer_config):
        try:
            name = optimizer_config["name"]
            name = self._load_name(name)
        except KeyError:
            raise KeyError("name field in optimizer config not found")
        except ValueError as e:
            raise ValueError(str(e))
        except TypeError as e:
            raise TypeError(str(e))

        try:
            lr = optimizer_config["lr"]
            lr = self._load_lr(lr)
        except KeyError:
            raise KeyError("lr field in optimizer config not found")
        except ValueError as e:
            raise ValueError(str(e))
        except TypeError as e:
            raise TypeError(str(e))

        if name in self.beta1_requiring:
            try:
                beta1 = optimizer_config["beta1"]
                beta1 = self._load_beta(beta1, 1)
            except TypeError as e:
                raise TypeError(str(e))
            except ValueError as e:
                raise ValueError(str(e))

        if name in self.beta1_and_beta2_requiring:
            try:
                beta1 = optimizer_config["beta1"]
                beta1 = self._load_beta(beta1, 1)

                beta2 = optimizer_config["beta2"]
                beta2 = self._load_beta(beta2, 2)
            except TypeError as e:
                raise TypeError(str(e))
            except ValueError as e:
                raise ValueError(str(e))

        if name == "adamw":
            try:
                wd = optimizer_config["wd"]
                wd = self._load_wd(wd)
            except TypeError as e:
                raise TypeError(str(e))
            except ValueError as e:
                raise ValueError(str(e))
            except KeyError as e:
                raise KeyError("Field wd in optimizer config not found")

        match name:
            case "adam":
                return Adam(learning_rate=lr, momentum_coefficient_1=beta1, momentum_coefficient_2=beta2)
            case "adamw":
                return AdamW(learning_rate=lr, momentum_coefficient_1=beta1, momentum_coefficient_2=beta2, weight_decay=wd)
            case "gd":
                return GradientDescent(learning_rate=lr)
            case "gdm":
                return GradientDescentMomentum(learning_rate=lr, momentum_coefficient=beta1)
            case "rmsprop":
                return RMSprop(learning_rate=lr, gamma=beta1)
            case "adagrad":
                return AdaGrad(learning_rate=lr)

        return None

    def load_default_optimizer(self):
        print("Default optimizer will be used")
        return Adam()