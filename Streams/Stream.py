from abc import abstractmethod

class Stream:

    @abstractmethod
    def get_n_classes(self):
        pass

    @abstractmethod
    def get_stream(self):
        pass