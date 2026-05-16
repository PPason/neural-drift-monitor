from abc import abstractmethod

class Chart:

    def __init__(self, cut_first_n_chunks=0):
        self.cut_first_n_chunks = cut_first_n_chunks

    @abstractmethod
    def plot(self):
        pass

    @abstractmethod
    def save(self, filename, path):
        pass