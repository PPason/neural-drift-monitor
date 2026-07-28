import numpy as np
from nn.layer.DenseLayer import DenseLayer
from nn.regularization.Empty import Empty

class MLP:
    def __init__(self, n_epochs=100, threshold=0.5, random_state=None, batch_size=200):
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
        self.losses = []
        self.loss_fn = None
        self.is_fitted = False
        self.optimizer = None
        self.weights = []
        self.biases = []
        self.regularization = None
        self._classification_type = ''
        self.random_state = random_state
        self.n_classes = None
        self.batch_size = batch_size

    def add_layer(self, n_neurons, activation_function, initializer):
        self.n_neurons_in_layers.append(n_neurons)
        self.activation_functions.append(activation_function)
        self.initializers.append(initializer)

    def add_loss_function(self, loss_function):
        self.loss_fn = loss_function
        self.loss_function_added = True

        if self.loss_fn.name == 'CrossEntropy':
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

        if self.random_state is None:
            self.random_state = np.random.SeedSequence().entropy

        for i in range(len(self.n_neurons_in_layers)):
            layer = DenseLayer(self.activation_functions[i], self.optimizer.copy())
            self.initializers[i].set_random_state(self.random_state)
            self.initializers[i].initialize(layer, prev_neurons, self.n_neurons_in_layers[i])
            layer.optimizer.initialize(layer)
            self.layers.append(layer)

            prev_neurons = self.n_neurons_in_layers[i]

        self.layers_initialized = True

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

    def _collect_biases(self):
        biases = []

        for layer in self.layers:
            biases.append(layer.biases)

        return biases

    def set_params(self, weights, biases):
        for i, layer in enumerate(self.layers):
            layer.weights = weights[i]
            layer.biases = biases[i]

    def _one_hot_encoding(self, y):
        y = np.array(y, dtype=int)
        out = np.zeros((y.shape[0], self.n_classes))
        out[np.arange(y.shape[0]), y] = 1

        return out

    def fit(self, X, y):
        if not self.optimizer or not self.loss_function_added:
            return None

        if not self.layers_initialized:
            self._initialize_layers(X)

        if self._classification_type == 'binary':
            y = y.reshape(-1, 1)

        # multiclass
        else:
            y = self._one_hot_encoding(y)

        for epoch in range(self.n_epochs):

            shuffle = np.random.permutation(X.shape[0])

            X, y = X[shuffle], y[shuffle]

            batch_losses = []

            for start in range(0, X.shape[0], self.batch_size):
                end = start + self.batch_size

                batch_X = X[start:end]
                batch_y = y[start:end]

                y_pred = self._forward(batch_X)

                loss = self.loss_fn.value(batch_y, y_pred)
                batch_losses.append(loss)

                grad = self.loss_fn.backward(batch_y, y_pred)

                self._backward(grad)

                for layer in self.layers:
                    layer.optimizer.apply_regularization(self.regularization, layer)
                    layer.optimizer.clip(layer)
                    layer.optimize()

            self.losses.append(np.mean(batch_losses))

        self.is_fitted = True

        return self

    def partial_fit(self, X, y, classes=None):
        if not self.optimizer or not self.loss_function_added:
            return None

        if self.n_classes is None:
            self.n_classes = len(classes)

        if not self.layers_initialized:
            self._initialize_layers(X)

        if self._classification_type == 'binary':
            y = y.reshape(-1, 1)

        # multiclass
        else:
            y = self._one_hot_encoding(y)

        shuffle = np.random.permutation(X.shape[0])

        X, y = X[shuffle], y[shuffle]

        batch_losses = []

        for start in range(0, X.shape[0], self.batch_size):
            end = start + self.batch_size

            batch_X = X[start:end]
            batch_y = y[start:end]

            y_pred = self._forward(batch_X)

            loss = self.loss_fn.value(batch_y, y_pred)
            batch_losses.append(loss)

            grad = self.loss_fn.backward(batch_y, y_pred)

            self._backward(grad)

            for layer in self.layers:
                layer.optimizer.apply_regularization(self.regularization, layer)
                layer.optimizer.clip(layer)
                layer.optimize()

        self.losses.append(np.mean(batch_losses))

        self.weights = self._collect_weights()
        self.biases = self._collect_biases()

        self.is_fitted = True

        return self

    def predict(self, X):
        if self.is_fitted:
            predictions = self._predict_forward(X)

            if self._classification_type == 'binary':
                return (predictions > self.threshold).astype(int).reshape(-1)

            else:
                predictions = self.loss_fn._softmax(predictions)
                return np.argmax(predictions, axis=1)

        return None