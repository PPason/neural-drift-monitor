class LossValidator:

    def __init__(self):
        self.available_filters = ["gaussian", "median"]

    def _validate_show(self, show):
        if show is None:
            raise TypeError("Batch size cannot be None")

        if not isinstance(show, bool):
            raise ValueError("show has to true/false")

        return True

    def _validate_cut_first_n_chunks(self, cut_first_n_chunks):
        if cut_first_n_chunks is None:
            raise TypeError("cut_first_n_chunks cannot be None")

        if not isinstance(cut_first_n_chunks, int):
            raise ValueError("cut_first_n_chunks has to be a positive integer")

        if cut_first_n_chunks < 0:
            raise ValueError("cut_first_n_chunks must be non-negative integer")

        return True

    def _validate_filter(self, filter):
        if filter is None:
            return True

        if filter not in self.available_filters:
            raise ValueError("Invalid filter, use gaussian or median")

        return True

    def _validate_filter_attribute(self, filter_attribute):
        if filter_attribute is None:
            return True

        if not isinstance(filter_attribute, float):
            raise TypeError("filter_attribute must be a float")

        if filter_attribute <= 0:
            raise ValueError("filter_attribute must be positive float")

        return True

    def validate_loss(self, loss_config):
        try:
            show = loss_config["show"]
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
            cut_first_n_chunks = loss_config["cut_first_n_chunks"]
            self._validate_cut_first_n_chunks(cut_first_n_chunks)
        except KeyError:
            raise KeyError("field cut_first_n_chunks is missing")
        except ValueError as e:
            raise ValueError(str(e))
        except TypeError as e:
            raise TypeError(str(e))

        try:
            filter= loss_config["filter"]
            self._validate_filter(filter)
        except KeyError:
            raise KeyError("field filter is missing")
        except ValueError as e:
            raise ValueError(str(e))

        try:
            filter_attribute = loss_config["filter_attribute"]
            self._validate_filter_attribute(filter_attribute)
        except KeyError:
            raise KeyError("field filter_attribute is missing")
        except ValueError as e:
            raise ValueError(str(e))
        except TypeError as e:
            raise TypeError(str(e))

        return True