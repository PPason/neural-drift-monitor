from abc import abstractmethod

class Detector:

    def __init__(self, threshold, min_length):
        self.threshold = threshold
        self.min_length = min_length
        self.detections = 0

    def _detection_regions(self, detections):
        if len(detections) == 0:
            return []

        regions = []
        region = []

        for i in range(len(detections)):
            if detections[i] == 1:
                region.append(i)

            else:
                if len(region) >= 1:
                    regions.append(region)
                region = []

        start_end_regions = []

        for i in range(len(regions)):
            start = regions[i][0]
            end = regions[i][-1]

            if end - start >= self.min_length:
                start_end_regions.append((start, end))

        self.detections = len(start_end_regions)

        return start_end_regions

    @abstractmethod
    def _calibration(self):
        pass

    @abstractmethod
    def detect(self, *args):
        pass