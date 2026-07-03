from abc import abstractmethod

class Detector:

    def __init__(self, threshold):
        self.threshold = threshold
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
            start_end_regions.append((regions[i][0], regions[i][-1]))

        return start_end_regions

    @abstractmethod
    def detect(self, *args):
        pass