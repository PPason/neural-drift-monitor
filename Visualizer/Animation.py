from abc import abstractmethod, ABC

class Animation(ABC):

    def __init__(self, cut_first_n_chunks=0, show=True):
        self.cut_first_n_chunks = cut_first_n_chunks
        self.format = ".gif"
        self.show = show

    @abstractmethod
    def plot(self):
        pass

    @abstractmethod
    def save(self):
        pass