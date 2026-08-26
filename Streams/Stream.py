from abc import abstractmethod, ABC

class Stream(ABC):

    @abstractmethod
    def get_classes(self):
        pass

    @abstractmethod
    def get_stream(self):
        pass