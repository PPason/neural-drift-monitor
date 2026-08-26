from abc import abstractmethod, ABC

class Chart(ABC):

    def __init__(self, cut_first_n_chunks=0):
        self.cut_first_n_chunks = cut_first_n_chunks
        self.format = ".png"

    @abstractmethod
    def plot(self):
        pass

    @abstractmethod
    def save(self):
        pass