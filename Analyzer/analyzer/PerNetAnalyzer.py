from Monitor.PerNet import PerNet
from Analyzer.analyzer.Analyzer import Analyzer
from Analyzer.analyzer.Layer import Layer

class PerNetAnalyzer(Analyzer, PerNet):

    def __init__(self, delta_t=1):
        super().__init__(delta_t)
        # whole nn is treated as one layer (in computations) due to flatten of weights matrices
        self.net = Layer(0, delta_t)

    def analyze(self, weights):
        self._update_weights(weights)

        self.net.velocity()
        self.net.acceleration()
        self.net.ema_velocity()
        self.net.ema_acceleration()

    def _update_weights(self, weights):
        self.net.update_weights(weights)

    def get_metrics(self):
        return {
            "velocity": self.net.velocities,
            "acceleration": self.net.accelerations,
            "ema_velocity": self.net.ema_velocities,
            "ema_acceleration": self.net.ema_accelerations
        }

    def get_last_metrics(self):
        return {
            "velocity": self.net.velocities[-1],
            "acceleration": self.net.accelerations[-1],
            "ema_velocity": self.net.ema_velocities[-1],
            "ema_acceleration": self.net.ema_accelerations[-1]
        }