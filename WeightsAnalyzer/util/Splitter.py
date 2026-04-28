class Splitter:

    def split(self, weights, layers):
        for (weight, layer) in zip(weights, layers):
            layer.set_new(weight)