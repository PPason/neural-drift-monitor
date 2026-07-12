from Streams.utils.ChunkNormalization import ChunkNormalization

class Empty(ChunkNormalization):

    def __init__(self):
        super().__init__()
        self.name = 'Empty'

    def normalize(self, X_chunk):
        return X_chunk