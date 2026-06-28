class OptimizerValidator:

    def __init__(self):
        self.available_names = ["adam", "adamw", "gd", "gdm", "rmsprop", "adagrad"]
        self.beta2_requiring = ["adam", "adamw"]
        self.wd_requiring = ["adamw"]

    def _validate_name(self, name):
        if name is None:
            raise ValueError("name can't be None")

        if name not in self.available_names:
            raise ValueError("Invalid optimizer name, use adam, adamw, gd, gdm, rmsprop or adagrad")

        if not isinstance(name, str):
            raise TypeError("name must be a string")

        return True

    def _validate_lr(self, lr):
        if lr is None:
            raise ValueError("lr can't be None")

        if not isinstance(lr, float):
            raise TypeError("lr must be a float")

        if lr <= 0:
            raise ValueError("lr must be positive")

        return True

    def _validate_beta1(self, beta1):
        if beta1 is None:
            raise ValueError("beta1 can't be None")

        if not isinstance(beta1, float):
            raise TypeError(f"beta1 must be a float")

        if beta1 <= 0:
            raise ValueError(f"beta1 must be positive")

        return True

    def _validate_beta2(self, beta2):
        if beta2 is None:
            raise ValueError("beta2 can't be None")

        if not isinstance(beta2, float):
            raise TypeError(f"beta2 must be a float")

        if beta2 <= 0:
            raise ValueError(f"beta2 must be positive")

        return True

    def _validate_wd(self, wd):
        if wd is None:
            raise ValueError("wd can't be None")

        if not isinstance(wd, float):
            raise TypeError(f"wd must be a float")

        if wd <= 0:
            raise ValueError(f"wd must be positive")

        return True

    def _validate_clip_threshold(self, clip_threshold):
        if clip_threshold is None:
            raise ValueError("clip_threshold can't be None")

        if not isinstance(clip_threshold, float):
            raise TypeError(f"clip_threshold must be a float")

        if clip_threshold < 0:
            raise ValueError(f"clip_threshold must non-negative")

        return True

    def validate_optimizer(self, optimizer_config):
        try:
            name = optimizer_config["name"]
            self._validate_name(name)
        except KeyError:
            raise KeyError("name field in optimizer config not found")
        except ValueError as e:
            raise ValueError(str(e))
        except TypeError as e:
            raise TypeError(str(e))

        try:
            lr = optimizer_config["lr"]
            self._validate_lr(lr)
        except KeyError:
            raise KeyError("lr field in optimizer config not found")
        except ValueError as e:
            raise ValueError(str(e))
        except TypeError as e:
            raise TypeError(str(e))

        try:
            beta1 = optimizer_config["beta1"]
            self._validate_beta1(beta1)
        except KeyError:
            raise KeyError("beta1 field in optimizer config not found")
        except ValueError as e:
            raise ValueError(str(e))
        except TypeError as e:
            raise TypeError(str(e))

        try:
            clip_threshold = optimizer_config["clip_threshold"]
            self._validate_clip_threshold(clip_threshold)
        except KeyError:
            raise KeyError("clip_threshold field in optimizer config not found")
        except ValueError as e:
            raise ValueError(str(e))
        except TypeError as e:
            raise TypeError(str(e))

        if name in self.beta2_requiring:
            try:
                beta2 = optimizer_config["beta2"]
                self._validate_beta2(beta2)
            except KeyError:
                raise KeyError("beta2 field in optimizer config not found")
            except ValueError as e:
                raise ValueError(str(e))
            except TypeError as e:
                raise TypeError(str(e))

        if name in self.wd_requiring:
            try:
                wd = optimizer_config["wd"]
                self._validate_wd(wd)
            except KeyError:
                raise KeyError("wd field in optimizer config not found")
            except ValueError as e:
                raise ValueError(str(e))
            except TypeError as e:
                raise TypeError(str(e))

        return True