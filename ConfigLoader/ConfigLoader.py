import json

from strlearn.streams import StreamGenerator

from ConfigLoader.Error import Error
from ConfigLoader.model.ModelLoader import ModelLoader

class ConfigLoader:

    def __init__(self):
        self.model_loader = ModelLoader()

    def _load_default_stream(self):
        return StreamGenerator(n_chunks=1000, chunk_size=200, n_drifts=3, concept_sigmoid_spacing=999)

    def _load_stream(self, stream_config):
        path = stream_config["path"]
        normalization = stream_config["normalization"]
        alpha = stream_config["alpha"]
        n_drifts = stream_config["n_drifts"]
        sigmoid_concept_spacing = stream_config["sigmoid_concept_spacing"]
        n_chunks = stream_config["n_chunks"]
        chunk_size = stream_config["chunk_size"]

    def load_config(self, path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                config = json.load(f)

        except FileNotFoundError:
            print("File not found")
            return None

        try:
            model = config["model"]
            model = self.model_loader.load_model(model)

        except KeyError:
            print("Default model will be used")
            model = self.model_loader.load_default_model()
        except Error as e:
            print(str(e))
            return None

        return model

        # try:
        #     stream = config["stream"]
        #
        # except NameError:
        #     stream = self._load_default_stream()
        #     print("Default stream will be used")
        #
        # try:
        #     raport = config["raport"]
        #
        # except NameError:
        #     print("Default raport will be used")