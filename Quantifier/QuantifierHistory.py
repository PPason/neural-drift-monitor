from copy import deepcopy

class QuantifierHistory:

    def __init__(self):
        self.history_pca_layers = None
        self.history_pca_net = None

        self.pca_variance_layers = None
        self.pca_variance_net = None

    def put_pca_layer(self, weights_layer_pca, pca_variance):
        weights = deepcopy(weights_layer_pca)

        self.history_pca_layers = weights
        self.pca_variance_layers = pca_variance

    def put_pca_net(self, weights_net_pca, pca_variance):
        weights = deepcopy(weights_net_pca)

        self.history_pca_net = weights
        self.pca_variance_net = pca_variance