from Streams.utils.ChunkNormalization import ChunkNormalization

class Empty(ChunkNormalization):

    def __init__(self):
        super().__init__()

    def normalize(self, X_chunk):
        return X_chunk