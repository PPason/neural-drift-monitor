class StreamValidator:

    def __init__(self):
        self.available_normalization = ["ema", "first_chunk"]
        self.alpha_requiring = ["ema"]

    def _validate_path(self, path):
        if path is None:
            return None

        if not isinstance(path, str):
            raise TypeError('path must be a string')

        if not path.endswith(".csv"):
            raise ValueError('path must end with ".csv"')

        return True

    def _validate_normalization(self, normalization):
        if normalization is None:
            return None

        if not isinstance(normalization, str):
            raise TypeError('normalization must be a string')

        if normalization not in self.available_normalization:
            raise ValueError('normalization must be one of {}'.format(self.available_normalization))

        return True

    def _validate_random_state(self, random_state):
        if random_state is None:
            return None

        if not isinstance(random_state, int):
            raise ValueError("random_state has to be a positive integer or null")

        if random_state < 1:
            raise ValueError("random_state has to be a positive integer or null")

        return True

    def _validate_alpha(self, alpha):
        if alpha is None:
            raise ValueError('alpha must be positive float')

        if not isinstance(alpha, float):
            raise TypeError('alpha must be a float')

        return True

    def _validate_n_drifts(self, n_drifts):
        if n_drifts is None:
            return None

        if not isinstance(n_drifts, int):
            raise ValueError("n_drifts has to be a positive integer")

        if n_drifts < 0:
            raise ValueError("n_drifts has to be a non-negative integer")

        return True

    def _validate_n_chunks(self, n_chunks):
        if n_chunks is None:
            return None

        if not isinstance(n_chunks, int):
            raise ValueError("n_chunks has to be a positive integer")

        if n_chunks < 1:
            raise ValueError("n_chunks has to be a positive integer")

        return True

    def _validate_chunk_size(self, chunk_size):
        if chunk_size is None:
            return None

        if not isinstance(chunk_size, int):
            raise ValueError("chunk_size has to be a positive integer")

        if chunk_size < 1:
            raise ValueError("chunk_size has to be a positive integer")

        return True

    def _validate_concept_sigmoid_spacing(self, concept_sigmoid_spacing):
        if concept_sigmoid_spacing is None:
            return None

        if not isinstance(concept_sigmoid_spacing, int):
            raise ValueError("concept_sigmoid_spacing has to be a positive integer")

        if concept_sigmoid_spacing < 1:
            raise ValueError("concept_sigmoid_spacing has to be a positive integer")

        return True

    def _validate_incremental(self, incremental):
        if incremental is None:
            return None

        if not isinstance(incremental, bool):
            raise ValueError("incremental has to be boolean")

        return True

    def validate_stream(self, stream_config):
        try:
            path = stream_config["path"]
            self._validate_path(path)
        except KeyError:
            raise KeyError("field path is missing")
        except ValueError as e:
            raise ValueError(str(e))
        except TypeError as e:
            raise TypeError(str(e))

        if path is not None:
            try:
                with open(path, "r") as stream:
                    pass
            except FileNotFoundError:
                raise FileNotFoundError("wrong path")

        try:
            normalization_method = stream_config["normalization_method"]
            self._validate_normalization(normalization_method)
        except KeyError:
            raise KeyError("field normalization_method is missing")
        except TypeError as e:
            raise TypeError(str(e))
        except ValueError as e:
            raise ValueError(str(e))

        if normalization_method in self.alpha_requiring:
            try:
                alpha = stream_config["alpha"]
                self._validate_alpha(alpha)
            except KeyError:
                raise KeyError("field alpha is missing")
            except TypeError as e:
                raise TypeError(str(e))
            except ValueError as e:
                raise ValueError(str(e))

        try:
            chunk_size = stream_config["chunk_size"]
            self._validate_chunk_size(chunk_size)
        except KeyError:
            raise KeyError("field chunk_size is missing")
        except ValueError as e:
            raise ValueError(str(e))

        if path is None:
            try:
                n_drifts = stream_config["n_drifts"]
                self._validate_n_drifts(n_drifts)
            except KeyError:
                raise KeyError("field n_drifts is missing")
            except ValueError as e:
                raise ValueError(str(e))

            try:
                concept_sigmoid_spacing = stream_config["concept_sigmoid_spacing"]
                self._validate_concept_sigmoid_spacing(concept_sigmoid_spacing)
            except KeyError:
                raise KeyError("field concept_sigmoid_spacing is missing")
            except ValueError as e:
                raise ValueError(str(e))

            try:
                n_chunks = stream_config["n_chunks"]
                self._validate_n_chunks(n_chunks)
            except KeyError:
                raise KeyError("field n_chunks is missing")
            except ValueError as e:
                raise ValueError(str(e))

            try:
                incremental = stream_config["incremental"]
                self._validate_incremental(incremental)
            except KeyError:
                raise KeyError("field incremental is missing")
            except ValueError as e:
                raise ValueError(str(e))

            try:
                random_state = stream_config["random_state"]
                self._validate_random_state(random_state)
            except KeyError:
                raise KeyError("field random_state is missing")
            except ValueError as e:
                raise ValueError(str(e))

        return True