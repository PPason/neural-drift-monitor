class LayerInfo:

    def __init__(self, mlp):
        self.mlp = mlp

    def show_layers_pre_fit(self, raw=False):
        print(f"amount of neurons")
        for neurons in self.mlp.n_neurons_in_layers:
            print(neurons)

        if raw:
            self._show_layers_pre_fit_raw()

        else:
            print(f"activation functions")
            for activation_function in self.mlp.activation_functions:
                print(activation_function.name)

            print(f"initializers")
            for initializer in self.mlp.initializers:
                print(initializer.name)

    def _show_layers_pre_fit_raw(self):
        print(f"activation functions")
        for activation_function in self.mlp.activation_functions:
            print(activation_function)

        print(f"initializers")
        for initializer in self.mlp.initializers:
            print(initializer)

    def show_layers_post_fit(self, raw=False):
        if not self.mlp.is_fitted:
            print("Haven't fitted")

        n_layer = 0
        for layer in self.mlp.layers:
            print(f"Layer {n_layer}: amount of neurons {layer.weights.shape[1]},"
                  f"activation function: {layer.activation_function.name},"
                  f"optimizer: {layer.optimizer.name},")
            n_layer += 1

    def show_weights_and_bias_shapes(self):
        n_layer = 0
        for layer in self.mlp.layers:
            print(f"Layer {n_layer},"
                  f" weights shape: {layer.weights.shape},"
                  f" bias shape: {layer.biases.shape}")
            n_layer += 1

    def show_weights_and_bias_grads_shapes(self):
        n_layer = 0
        for layer in self.mlp.layers:
            print(f"Layer {n_layer},"
                  f"Weights grad shape: {layer.weights_grad.shape},"
                  f"bias grad shape: {layer.biases_grad.shape}")
            n_layer += 1