from abc import abstractmethod

class Filter:

    @abstractmethod
    def filter(self, data, attribute):
        pass