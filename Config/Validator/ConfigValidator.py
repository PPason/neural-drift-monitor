import json

from Config.Validator.model.ModelValidator import ModelValidator
from Config.Validator.raport.RaportValidator import RaportValidator
from Config.Validator.stream.StreamValidator import StreamValidator

class ConfigValidator:

    def __init__(self):
        self.model_validator = ModelValidator()
        self.stream_validator = StreamValidator()
        self.raport_validator = RaportValidator()

    def validate_config(self, path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                config = json.load(f)

        except FileNotFoundError:
            print(f"File {path} not found")
            return None

        # =========================================================
        # Model
        # =========================================================

        try:
            model = config["model"]
        except KeyError:
            print("model not found")
            return None

        try:
            self.model_validator.validate_model(model)
        except KeyError as e:
            print(str(e))
            return None
        except ValueError as e:
            print(str(e))
            return None
        except TypeError as e:
            print(str(e))
            return None

        # =========================================================
        # Stream
        # =========================================================

        try:
            stream = config["stream"]
        except KeyError:
            print("stream not found")
            return None

        try:
            self.stream_validator.validate_stream(stream)
        except KeyError as e:
            print(str(e))
            return None
        except ValueError as e:
            print(str(e))
            return None
        except TypeError as e:
            print(str(e))
            return None
        except FileNotFoundError as e:
            print(str(e))
            return None

        # =========================================================
        # Raport
        # =========================================================

        try:
            raport = config["raport"]

        except KeyError:
            print("raport not found")
            return None

        try:
            self.raport_validator.validate_raport(raport)
        except KeyError as e:
            print(str(e))
            return None
        except ValueError as e:
            print(str(e))
            return None
        except TypeError as e:
            print(str(e))
            return None

        return config