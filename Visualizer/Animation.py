from abc import abstractmethod, ABC

class Animation(ABC):

    def __init__(self, cut_first_n_chunks=0):
        self.cut_first_n_chunks = cut_first_n_chunks
        self.format = ".gif"

    @abstractmethod
    def plot(self):
        pass

    @abstractmethod
    def save(self):
        pass