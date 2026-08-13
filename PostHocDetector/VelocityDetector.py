import numpy as np
from PostHocDetector.Detector import Detector

class VelocityDetector(Detector):

    def __init__(self, threshold, min_length=10, grace_period=50, detection_moment="start"):
        super().__init__(threshold, min_length, grace_period, detection_moment)

    def detect(self, velocity):
        for i in range(len(velocity)):
            if velocity[i] is None:
                self.nones += 1
            else:
                break

        velocity = np.array(velocity[self.nones:])

        detections = velocity >= self.threshold

        detection_regions = self._detection_regions(detections, velocity)

        return detection_regions