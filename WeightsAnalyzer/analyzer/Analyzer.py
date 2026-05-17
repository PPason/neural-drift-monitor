from abc import abstractmethod

class Analyzer:

    @abstractmethod
    def analyze(self, weights):
        pass

    @abstractmethod
    def get_metrics(self):
        pass