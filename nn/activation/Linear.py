from nn.activation.ActivationFunction import ActivationFunction

class Linear(ActivationFunction):

    def value(self, z):
        return z

    def backward(self, z):
        return 1