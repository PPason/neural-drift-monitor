from Config.Loader.model.ModelLoader import ModelLoader
from Config.Loader.report.ReportLoader import ReportLoader
from Config.Loader.stream.StreamLoader import StreamLoader

class ConfigLoader:

    def __init__(self):
        self.model_loader = ModelLoader()
        self.stream_loader = StreamLoader()
        self.report_loader = ReportLoader()

    def _load_model(self, model_dict, n_classes):
        return self.model_loader.load_model(model_dict, n_classes)

    def _load_stream(self, stream_dict):
        return self.stream_loader.load_stream(stream_dict)

    def _load_report(self, raport_dict):
        return self.report_loader.load_report(raport_dict)

    def load_config(self, config_dict):
        model_dict = config_dict["model"]
        stream_dict = config_dict["stream"]
        report_dict = config_dict["report"]

        stream = self._load_stream(stream_dict)
        model = self._load_model(model_dict, stream.n_classes)
        report = self._load_report(report_dict)

        return model, stream, report