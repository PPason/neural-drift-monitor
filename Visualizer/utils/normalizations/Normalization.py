from abc import abstractmethod

class Normalization:

    @abstractmethod
    def normalize(self, weights):
        pass