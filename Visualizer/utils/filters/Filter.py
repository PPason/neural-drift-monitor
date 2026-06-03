from abc import abstractmethod

class Filter:

    def __init__(self, attribute):
        self.attribute = attribute

    @abstractmethod
    def check_attribute(self):
        pass

    @abstractmethod
    def filter(self, data):
        pass