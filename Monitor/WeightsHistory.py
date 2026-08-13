from copy import deepcopy
import numpy as np

class WeightsHistory:

    def __init__(self):
        self.history_layer = None
        self.history_net = None

        self.n_layers = None

    def put_layer(self, weights):
        weights = deepcopy(weights)

        if self.history_layer is None:
            self.n_layers = len(weights)
            self.history_layer = [None] * self.n_layers

            for layer in range(self.n_layers):
                self.history_layer[layer] = np.ravel(weights[layer])

        else:
            for layer in range(self.n_layers):
                self.history_layer[layer] = np.vstack((self.history_layer[layer], np.ravel(weights[layer])))

    def put_flattened_net(self, weights):
        weights = deepcopy(weights)

        if self.history_net is None:
            self.history_net = weights
        else:
            self.history_net = np.vstack((self.history_net, weights))