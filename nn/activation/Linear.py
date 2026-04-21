from nn.activation.ActivationFunction import ActivationFunction

class Linear(ActivationFunction):

    def __init__(self):
        super().__init__()
        self.name = 'Linear'

    def value(self, z):
        return z

    def backward(self, z):
        return 1