from copy import deepcopy

import numpy as np

from Visualizer.utils.normalizations.Normalization import Normalization

class FilterNormalization(Normalization):

    def normalize(self, weights):
        weights = deepcopy(weights)

        normalized_weights = []

        for layer in weights:
            normalized_layer = None

            for row in layer:
                row /= np.linalg.norm(row)

                if normalized_layer is None:
                    normalized_layer = np.array(row)

                else:
                    normalized_layer = np.vstack([normalized_layer, row])

            normalized_weights.append(normalized_layer)

        return normalized_weights