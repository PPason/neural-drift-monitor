from copy import deepcopy

import numpy as np

class WeightsHistory:

    def __init__(self):
        self.history_layers = None
        self.history_normalized_net = None

        self.n_layers = None

    def put_flattened_layer(self, weights):
        weights = deepcopy(weights)

        if self.history_layers is None:
            self.n_layers = len(weights)
            self.history_layers = [None] * self.n_layers

            for layer in range(self.n_layers):
                self.history_layers[layer] = np.ravel(weights[layer])

        else:
            for layer in range(self.n_layers):
                self.history_layers[layer] = np.vstack((self.history_layers[layer], np.ravel(weights[layer])))

    def put_flattened_net_normalized(self, weights):
        weights = deepcopy(weights)

        if self.history_normalized_net is None:
            self.history_normalized_net = weights
        else:
            self.history_normalized_net = np.vstack((self.history_normalized_net, weights))