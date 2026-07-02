from copy import deepcopy

import numpy as np

from Visualizer.utils.normalizations.Normalization import Normalization

class LayerNormalization(Normalization):

    def normalize(self, weights):
        weights = deepcopy(weights)

        normalized_weights = []

        for layer in weights:
            layer /= np.linalg.norm(layer)
            normalized_weights.append(layer)

        return normalized_weights