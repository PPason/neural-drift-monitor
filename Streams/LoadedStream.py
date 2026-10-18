import numpy as np
import pandas as pd
from strlearn.streams import CSVParser
from Streams.Stream import Stream

class LoadedStream(Stream):

    def __init__(self, path, chunk_size=200, normalization_method=None):
        super().__init__()
        self.path = path
        self.chunk_size = chunk_size
        self.n_classes = None
        self.normalization_method = normalization_method

    def get_classes(self):
        df = pd.read_csv(self.path)

        y = df.iloc[:, -1].to_numpy()

        unique_classes = np.unique(y)

        self.n_classes = len(unique_classes)

        return unique_classes.tolist()

    def get_stream(self):
        if self.n_classes is None:
            self.get_classes()

        return CSVParser(self.path, chunk_size=self.chunk_size, classes=self.n_classes)