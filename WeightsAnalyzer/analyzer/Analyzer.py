from abc import abstractmethod

class Analyzer:

    def __init__(self, delta_t=1):
        self.delta_t = delta_t

    @abstractmethod
    def analyze(self, weights):
        pass

    @abstractmethod
    def get_metrics(self):
        pass

    @abstractmethod
    def get_last_metrics(self):
        pass

    @abstractmethod
    def get_delta_w_t(self):
        pass

    @abstractmethod
    def get_delta_w_t_minus1(self):
        pass

    @abstractmethod
    def get_weights_history(self):
        pass