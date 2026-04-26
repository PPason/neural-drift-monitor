class Splitter:

    def split(self, weights, layers):
        for (layer, weight) in zip(weights, layers):
            layer.set_new(weight)