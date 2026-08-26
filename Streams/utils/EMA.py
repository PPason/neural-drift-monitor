import numpy as np
from Streams.utils.ChunkNormalization import ChunkNormalization

class EMA(ChunkNormalization):

    def __init__(self, alpha):
        super().__init__()
        self.name = 'EMA'

        self.alpha = alpha
        self.previous_chunk_mean = None
        self.previous_chunk_std = None

    def normalize(self, X_chunk):
        if self.previous_chunk_mean is None and self.previous_chunk_std is None:
            self.previous_chunk_mean = np.mean(X_chunk, axis=0)
            self.previous_chunk_std = np.std(X_chunk, axis=0)

        self.mean = self.alpha * np.mean(X_chunk, axis=0) + (1 - self.alpha) * self.previous_chunk_mean
        self.std = self.alpha * np.std(X_chunk, axis=0) + (1 - self.alpha) * self.previous_chunk_std

        self.std[self.std == 0] = 1

        return (X_chunk - self.mean)/self.std