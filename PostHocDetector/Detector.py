from abc import abstractmethod, ABC
import numpy as np

class Detector(ABC):

    def __init__(self, threshold, min_length, grace_period, detection_moment):
        self.threshold = threshold
        self.min_length = min_length
        self.n_detections = 0
        self.grace_period = grace_period
        self.detected_chunks = []
        self.nones = 0
        self.detection_moment = detection_moment

    def _detection_regions(self, detections, signal):
        if len(detections) == 0:
            return []

        regions = []
        region = []

        for i in range(len(detections)):
            if detections[i] == 1:
                if i > self.grace_period:
                    region.append(i)

            else:
                if len(region) >= 1:
                    regions.append(region)
                region = []

        if len(region) > 0:
            regions.append(region)

        start_end_regions = []

        for i in range(len(regions)):
            start = regions[i][0]
            end = regions[i][-1]

            if end - start + 1 >= self.min_length:
                start_end_regions.append((start, end))

                if self.detection_moment == "start":
                    self.detected_chunks.append(start+self.nones)

                if self.detection_moment == "middle":
                    self.detected_chunks.append(round((start+end+self.nones)/2))

                if self.detection_moment == "max":
                    max = np.argmax(signal[start+self.nones:end+self.nones])
                    self.detected_chunks.append(start+self.nones+max)

        self.n_detections = len(start_end_regions)

        return start_end_regions

    @abstractmethod
    def detect(self, *args):
        pass