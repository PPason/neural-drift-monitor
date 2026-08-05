from copy import deepcopy

class QuantifierHistory:

    def __init__(self):
        self.history_pca_layers = None
        self.history_pca_net = None

        self.history_diff_pca_net = None
        self.history_diff_pca_layers = None

        self.pca_variance_layers = None
        self.pca_variance_net = None

        self.pca_variance_diff_layers = None
        self.pca_variance_diff_net = None

    def put_pca_layer(self, weights_layer_pca, pca_variance):
        weights = deepcopy(weights_layer_pca)

        self.history_pca_layers = weights
        self.pca_variance_layers = pca_variance

    def put_pca_net(self, weights_net_pca, pca_variance):
        weights = deepcopy(weights_net_pca)

        self.history_pca_net = weights
        self.pca_variance_net = pca_variance

    def put_pca_diff_net(self, weights_diff_net_pca, pca_variance):
        weights = deepcopy(weights_diff_net_pca)

        self.history_diff_pca_net = weights
        self.pca_variance_diff_net = pca_variance

    def put_pca_diff_layer(self, weights_diff_layers_pca, pca_variance):
        weights = deepcopy(weights_diff_layers_pca)

        self.history_diff_pca_layers = weights
        self.pca_variance_diff_layers = pca_variance