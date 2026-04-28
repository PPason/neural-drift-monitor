from nn.optimizer.Optimizer import Optimizer

class GradientDescent(Optimizer):

    def __init__(self, learning_rate=0.001, clip_threshold=1):
        super().__init__(learning_rate, clip_threshold)
        self.name = 'GradientDescent'

    def initialize(self, layer):
        return

    def optimize(self, layer):
        layer.weights -= self.learning_rate * layer.weights_grad
        layer.biases -= self.learning_rate * layer.biases_grad