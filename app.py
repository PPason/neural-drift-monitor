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
from save_config import SAVING_DIR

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

threshold, min_length = detector.threshold, detector.min_length

if detector.threshold == 'auto' and detector.min_length == 'auto':
    calibrator = Calibrator(mlp)

    if isinstance(detector, VelocityDetector):
        threshold, min_length = calibrator.calibrate_velocity()

    if isinstance(detector, EMADetector):
        threshold, min_length = calibrator.calibrate_ema()

    detector.threshold = threshold
    detector.min_length = min_length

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

magnitudes_per_net = monitor.quantifier.distance_net(detector.detected_chunks, 50)
magnitudes_per_layer = monitor.quantifier.distance_layers(detector.detected_chunks, 50)

detection_chart.plot()

print(f"Charts and animations are saved in {SAVING_DIR}")

print("=======================================")

print("Model")
print("TBD")

print("=======================================")

print("Stream")
print("TBD")

print("=======================================")

print("Detector")
print(f"threshold: {threshold}")
print(f"min_length: {min_length}")
print(f"Detected at chunks: {[x for x in detector.detected_chunks if x is not None]}")

print("Magnitudes:")

n_layers = len(magnitudes_per_layer)
n_detections = len(magnitudes_per_net)

first_line = "  Chunks  |"
net_line = "  Net     |"

for i in range(n_detections):
    first_line += f"    {detector.detected_chunks[i]}    |"
    net_line += f"   {magnitudes_per_net[i]:.3f}   |"

print(first_line)
print(net_line)

for i in range(n_layers):
    layer_line = f"  Layer {i} |"

    for j in range(n_detections):
        layer_line += f"   {magnitudes_per_layer[i][j]:.3f}   |"

    print(layer_line)

plt.show()