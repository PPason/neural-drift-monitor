from abc import abstractmethod

class Stream:

    @abstractmethod
    def get_amount_of_classes(self):
        pass

    @abstractmethod
    def get_stream(self):
        pass