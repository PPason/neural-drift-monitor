from abc import abstractmethod

class ChunkNormalization:

    def __init__(self):
        self.mean = None
        self.std = None

    @abstractmethod
    def normalize(self, X_chunk):
        pass