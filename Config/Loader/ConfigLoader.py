from Config.Loader.model.ModelLoader import ModelLoader
from Config.Loader.stream.StreamLoader import StreamLoader

class ConfigLoader:

    def __init__(self):
        self.model_loader = ModelLoader()
        self.stream_loader = StreamLoader()

    def _load_model(self, model_dict):
        return self.model_loader.load_model(model_dict)

    def _load_stream(self, stream_dict):
        return self.stream_loader.load_stream(stream_dict)

    def _load_raport(self, raport_dict):
        pass

    def load_config(self, config_dict):
        model_dict = config_dict["model"]
        stream_dict = config_dict["stream"]
        raport_dict = config_dict["raport"]

        model = self._load_model(model_dict)
        stream = self._load_stream(stream_dict)
        raport = self._load_raport(raport_dict)

        return model, stream, raport