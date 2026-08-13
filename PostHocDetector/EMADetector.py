import numpy as np
from PostHocDetector.Detector import Detector

class EMADetector(Detector):

    def __init__(self, threshold, min_length=10, grace_period=0, detection_moment="start"):
        super().__init__(threshold, min_length, grace_period, detection_moment)

    def detect(self, velocity, ema_velocity):
        for i in range(len(velocity)):
            if velocity[i] is None:
                self.nones += 1
            else:
                break

        signal = np.array(velocity[self.nones:]) - np.array(ema_velocity[self.nones:])

        detections = signal >= self.threshold

        detection_regions = self._detection_regions(detections, signal)

        return detection_regions