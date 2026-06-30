import copy
import numpy as np
import pandas as pd
import strlearn as sl
from Streams.utils.EMA import EMA
from Streams.utils.Empty import Empty
from Streams.utils.FirstChunk import FirstChunk

class StreamLoader:

    def __init__(self, mlp, monitor):
        self.mlp = mlp
        self.monitor = monitor

    def _init_normalization_method(self, normalization_method, alpha):
        match normalization_method:
            case "ema":
                return EMA(alpha)
            case "first_chunk":
                return FirstChunk()
            case _:
                return Empty()

    def _get_amount_of_classes(self, path):
        df = pd.read_csv(path)

        y = df.iloc[:, -1].to_numpy()

        unique_classes = np.unique(y)

        return unique_classes.tolist(), len(y)

    def perform(self, path, chunk_size, normalization_method="ema", alpha=0.05):
        if not path.endswith(".csv"):
            return

        normalization = self._init_normalization_method(normalization_method, alpha)

        classes, amount = self._get_amount_of_classes(path)

        mapped_classes = [i for i in range(len(classes))]

        stream = sl.streams.CSVParser(path, chunk_size=chunk_size)

        while not stream.is_dry():
            X_chunk, y_chunk = stream.get_chunk()

            if X_chunk.shape[0] == 0:
                break

            X_chunk_normalized = normalization.normalize(X_chunk)

            mapped_y = []

            for i, label in enumerate(y_chunk):
                mapped_y.append(mapped_classes[classes.index(label)])

            self.mlp.partial_fit(X_chunk_normalized, np.array(mapped_y), classes=classes)
            self.monitor.add_weights(copy.deepcopy(self.mlp.weights))