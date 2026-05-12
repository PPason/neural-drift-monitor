import numpy as np
from nn.layer.DenseLayer import DenseLayer
from nn.regularization.Empty import Empty

class MLP:
    def __init__(self,n_epochs=100, threshold=0.5, random_state=None):
        self.n_epochs = n_epochs
        self.layers = []
        self.threshold = threshold
        self.n_neurons_in_layers = []
        self.activation_functions = []
        self.initializers = []
        self.layers_initialized = False
        self.optimizer_added = False
        self.loss_function_added = False
        self.regularization_added = False
        self.errors = []
        self.loss = None
        self.is_fitted = False
        self.optimizer = None
        self.weights = []
        self.regularization = None
        self._classification_type = ''
        self.random_state = random_state

    def add_layer(self, n_neurons, activation_function, initializer):
        self.n_neurons_in_layers.append(n_neurons)
        self.activation_functions.append(activation_function)
        self.initializers.append(initializer)

    def add_loss_function(self, loss_function):
        self.loss = loss_function
        self.loss_function_added = True

        if self.loss.name == 'CrossEntropyWithSoftmax':
            self._classification_type = 'multiclass'
        else:
            self._classification_type = 'binary'

    def add_optimizer(self, optimizer):
        self.optimizer = optimizer
        self.optimizer_added = True

    def add_regularization(self, regularization):
        self.regularization = regularization
        self.regularization_added = True

    def _initialize_layers(self, X):
        prev_neurons = X.shape[1]

        if not self.regularization_added:
            self.regularization = Empty(0)

        self.loss.set_regularization(self.regularization)

        for i in range(len(self.n_neurons_in_layers)):
            layer = DenseLayer(self.activation_functions[i], self.optimizer.copy(), self.regularization)
            self.initializers[i].set_random_state(self.random_state)
            self.initializers[i].initialize(layer, prev_neurons, self.n_neurons_in_layers[i])
            layer.optimizer.initialize(layer)
            self.layers.append(layer)

            prev_neurons = self.n_neurons_in_layers[i]

        self.layers_initialized = True

    def initializer_layers_manually_and_get_weights(self, X):
        self._initialize_layers(X)

        return self._collect_weights()

    def _backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def _forward(self, X):
        value = X
        for layer in self.layers:
            value = layer.forward(value)

        return value

    def _predict_forward(self, X):
        value = X
        for layer in self.layers:
            value = layer.predict_forward(value)

        return value

    def _collect_weights(self):
        weights = []

        for layer in self.layers:
            weights.append(layer.weights)

        return weights

    def _one_hot_encoding(self, y):
        arr = np.array(y)
        encoded_arr = np.zeros((arr.size, arr.max() + 1), dtype=int)
        encoded_arr[np.arange(arr.size), arr] = 1

        return encoded_arr

    #def set_weights(self, weights):
    #    for (weight, layer) in zip(weights, self.layers):
    #        layer.weights = weight

    def fit(self, X, y):
        if not self.optimizer and not self.loss_function_added:
            return None

        if not self.layers_initialized:
            self._initialize_layers(X)

        if self._classification_type == 'binary':
            y = y.reshape(-1, 1)

        # multiclass
        else:
            y = self._one_hot_encoding(y)

        for epoch in range(self.n_epochs):

            weights = self._collect_weights()
            weights_flatten = [x.ravel() for x in weights]

            y_pred = self._forward(X)

            self.loss.set_weights(np.concatenate(weights_flatten))
            error = self.loss.value(y, y_pred)
            self.errors.append(error)

            grad = self.loss.backward(y, y_pred)

            self._backward(grad)

            for layer in self.layers:
                layer.optimizer.clip(layer)
                layer.optimize()

        self.is_fitted = True
        return self

    def partial_fit(self, X, y):
        if not self.optimizer and not self.loss_function_added:
            return None

        if not self.layers_initialized:
            self._initialize_layers(X)

        if self._classification_type == 'binary':
            y = y.reshape(-1, 1)

        # multiclass
        else:
            y = self._one_hot_encoding(y)

        y_pred = self._forward(X)

        self.weights = self._collect_weights()

        weights_flatten = [x.ravel() for x in self.weights]

        self.loss.set_weights(np.concatenate(weights_flatten))
        error = self.loss.value(y, y_pred)
        self.errors.append(error)

        grad = self.loss.backward(y, y_pred)

        self._backward(grad)

        for layer in self.layers:
            layer.optimizer.clip(layer)
            layer.optimize()

        self.is_fitted = True
        return self

    def predict(self, X):
        if self.is_fitted:
            predictions = self._predict_forward(X)

            if self._classification_type == 'binary':
                return predictions > self.threshold

            # multiclass
            else:
                #predictions = self.loss._softmax(predictions)
                return np.argmax(predictions, axis=1)

        return None