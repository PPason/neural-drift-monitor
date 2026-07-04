import numpy as np

from PostHocDetector.Detector import Detector

class EMADetector(Detector):

    def __init__(self, threshold, min_length):
        super().__init__(threshold, min_length)

        if self.threshold == 'auto':
            self._calibration()

    def _calibration(self):
        pass

    def detect(self, velocity, ema_velocity):
        signal = np.array(velocity) - np.array(ema_velocity)

        detections = signal >= self.threshold

        detection_regions = self._detection_regions(detections)

        return detection_regions, signal