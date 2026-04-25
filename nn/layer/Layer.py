from abc import abstractmethod

class Layer:
    def __init__(self, activation_function, optimizer, regularization):
        self.activation_function = activation_function
        self.weights = None
        self.biases = None
        self.a = None
        self.weights_grad = None
        self.biases_grad = None
        self.z = None
        self.previous_a = None
        self.optimizer = optimizer
        self.regularization = regularization
        self.name = ''

    @abstractmethod
    def forward(self, previous_a):
        pass

    @abstractmethod
    def predict_forward(self, previous_a):
        pass

    @abstractmethod
    def backward(self, grad_from_previous_layer, batch_size):
        pass

    def optimize(self):
        self.optimizer.optimize(self)