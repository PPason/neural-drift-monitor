class DirectionTrajectoryValidator:

    def _validate_show(self, show):
        if show is None:
            raise TypeError("Batch size cannot be None")

        if not isinstance(show, bool):
            raise ValueError("show has to true/false")

        return True

    def _validate_per_net(self, per_net):
        if per_net is None:
            raise TypeError("per_net cannot be None")

        if not isinstance(per_net, bool):
            raise ValueError("per_net has to true/false")

        return True

    def _validate_per_layer(self, per_layer):
        if per_layer is None:
            raise TypeError("per_layer cannot be None")

        if not isinstance(per_layer, bool):
            raise ValueError("per_layer has to true/false")

        return True

    def _validate_cut_first_n_chunks(self, cut_first_n_chunks):
        if cut_first_n_chunks is None:
            raise TypeError("cut_first_n_chunks cannot be None")

        if not isinstance(cut_first_n_chunks, int):
            raise ValueError("cut_first_n_chunks has to be a positive integer")

        if cut_first_n_chunks < 0:
            raise ValueError("cut_first_n_chunks must be non-negative integer")

        return True

    def _validate_every_nth(self, every_nth):
        if every_nth is None:
            raise TypeError("every_nth cannot be None")

        if not isinstance(every_nth, int):
            raise ValueError("every_nth has to be a positive integer")

        if every_nth < 0:
            raise ValueError("every_nth must be non-negative integer")

        return True

    def validate_direction_trajectory(self, direction_trajectory_config):
        try:
            show = direction_trajectory_config["show"]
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
            cut_first_n_chunks = direction_trajectory_config["cut_first_n_chunks"]
            self._validate_cut_first_n_chunks(cut_first_n_chunks)
        except KeyError:
            raise KeyError("field cut_first_n_chunks is missing")
        except ValueError as e:
            raise ValueError(str(e))
        except TypeError as e:
            raise TypeError(str(e))

        try:
            per_net = direction_trajectory_config["per_net"]
            self._validate_per_net(per_net)
        except KeyError:
            raise KeyError("field per_net is missing")
        except TypeError as e:
            raise TypeError(str(e))
        except ValueError as e:
            raise ValueError(str(e))

        try:
            per_layer = direction_trajectory_config["per_layer"]
            self._validate_per_layer(per_layer)
        except KeyError:
            raise KeyError("field per_layer is missing")
        except TypeError as e:
            raise TypeError(str(e))
        except ValueError as e:
            raise ValueError(str(e))

        try:
            every_nth = direction_trajectory_config["every_nth"]
            self._validate_every_nth(every_nth)
        except KeyError:
            raise KeyError("field every_nth is missing")
        except TypeError as e:
            raise TypeError(str(e))
        except ValueError as e:
            raise ValueError(str(e))

        return True