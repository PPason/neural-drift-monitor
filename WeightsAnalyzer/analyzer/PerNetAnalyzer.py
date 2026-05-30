from Monitor.PerNet import PerNet
from WeightsAnalyzer.analyzer.Analyzer import Analyzer
from WeightsAnalyzer.analyzer.Layer import Layer

class PerNetAnalyzer(Analyzer, PerNet):

    def __init__(self):
        super().__init__()
        # whole nn is treated as one layer (in computations) due to flatten of weights matrices
        self.net = Layer(0)

    def analyze(self, weights):
        self._update_weights(weights)

        self.net.velocity()
        self.net.acceleration()
        self.net.ema_velocity()
        self.net.cosine_similarity()

    def _update_weights(self, weights):
        self.net.update_weights(weights)

    def get_metrics(self):
        return {
            "velocity": self.net.velocities,
            "acceleration": self.net.accelerations,
            "cosine_similarity": self.net.cosine_similarities,
            "ema_velocity": self.net.ema_velocities,
            "one_minus_similarity": self.net.one_minus_similarities
        }

    def get_last_metrics(self):
        return {
            "velocity": self.net.velocities[-1],
            "acceleration": self.net.accelerations[-1],
            "cosine_similarity": self.net.cosine_similarities[-1],
            "ema_velocity": self.net.ema_velocities[-1],
            "one_minus_similarity": self.net.one_minus_similarities[-1]
        }