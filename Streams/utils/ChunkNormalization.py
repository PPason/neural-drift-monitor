from abc import abstractmethod, ABC

class ChunkNormalization(ABC):

    def __init__(self):
        self.mean = None
        self.std = None
        self.name = ''

    @abstractmethod
    def normalize(self, X_chunk):
        pass