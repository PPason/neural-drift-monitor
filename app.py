import copy
import numpy as np
from matplotlib import pyplot as plt
from Config.Loader.ConfigLoader import ConfigLoader
from Config.Validator.ConfigValidator import ConfigValidator
from pathlib import Path
from PostHocDetector.Calibrator import Calibrator
from PostHocDetector.EMADetector import EMADetector
from PostHocDetector.VelocityDetector import VelocityDetector
from Visualizer.detection.DetectionChart import DetectionChart

BASE_DIR = Path(__file__).parent
config_file = BASE_DIR / "config.json"

validator = ConfigValidator()

validated_config = validator.validate_config(config_file)

if validated_config is None:
    print("Config validation failed")
    exit(0)

loader = ConfigLoader()

mlp, stream, report = loader.load_config(validated_config)

monitor = report[0]
loss_chart = report[1]
detector = report[2]

classes = stream.get_classes()

mapped_classes = [i for i in range(len(classes))]

normalization_method = stream.normalization_method

stream = stream.get_stream()

while not stream.is_dry():
    X_chunk, y_chunk = stream.get_chunk()

    if X_chunk.shape[0] == 0:
        break

    X_chunk_normalized = normalization_method.normalize(X_chunk)

    mapped_y = []

    for i, label in enumerate(y_chunk):
        mapped_y.append(mapped_classes[classes.index(label)])

    mlp.partial_fit(X_chunk_normalized, np.array(mapped_y), classes=classes)
    monitor.add_weights(copy.deepcopy(mlp.weights))

monitor.plot()

if loss_chart is not None:
    loss_chart.errors = mlp.errors
    loss_chart.plot()

if detector.threshold == 'auto' and detector.min_length == 'auto':
    calibrator = Calibrator(mlp)

    threshold, min_length = None, None

    if isinstance(detector, VelocityDetector):
        threshold, min_length = calibrator.calibrate_velocity()

    if isinstance(detector, EMADetector):
        threshold, min_length = calibrator.calibrate_ema()

    detector.threshold = threshold
    detector.min_length = min_length

    print("threshold:", threshold)
    print("min_length:", min_length)

detected_regions = None
detection_chart = None

if isinstance(detector, VelocityDetector):
    velocity = monitor.analyzers[0].get_metrics()["velocity"]

    detected_regions = detector.detect(velocity)
    detection_chart = DetectionChart(velocity, detected_regions, detector.threshold, save_chart=True)

if isinstance(detector, EMADetector):
    velocity = monitor.analyzers[0].get_metrics()["velocity"]
    ema_velocity = monitor.analyzers[0].get_metrics()["ema_velocity"]

    detected_regions = detector.detect(velocity, ema_velocity)
    detection_chart = DetectionChart(np.array(velocity) - np.array(ema_velocity), detected_regions, detector.threshold, save_chart=True)

detection_chart.plot()

plt.show()