import numpy as np
from Streams.utils.ChunkNormalization import ChunkNormalization

class FirstChunk(ChunkNormalization):

    def __init__(self):
        super().__init__()
        self.first_chunk = False
        self.name = 'First chunk'

    def normalize(self, X_chunk):
        if not self.first_chunk:
            self.first_chunk = True

            self.mean = np.mean(X_chunk, axis=0)
            self.std = np.std(X_chunk, axis=0)

            self.std[self.std == 0] = 1

        return (X_chunk - self.mean) / self.std