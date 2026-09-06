import copy
import numpy as np
from Config.Loader.ConfigLoader import ConfigLoader
from Config.Validator.ConfigValidator import ConfigValidator
from pathlib import Path
from PostHocDetector.Calibrator import Calibrator
from PostHocDetector.EMADetector import EMADetector
from PostHocDetector.VelocityDetector import VelocityDetector
from Streams.GeneratedStream import GeneratedStream
from Streams.LoadedStream import LoadedStream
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
quantifier_windows = report[3]
analysis_type = report[4]
initial_fit = report[5]
magnitude_window_size = quantifier_windows[0]
angle_window_size = quantifier_windows[1]

classes = stream.get_classes()

mapped_classes = [i for i in range(len(classes))]

normalization_method = stream.normalization_method

valid_stream = stream.get_stream()

first = True

while not valid_stream.is_dry():
    X_chunk, y_chunk = valid_stream.get_chunk()

    if X_chunk.shape[0] == 0:
        break

    X_chunk_normalized = normalization_method.normalize(X_chunk)

    mapped_y = []

    for i, label in enumerate(y_chunk):
        mapped_y.append(mapped_classes[classes.index(label)])

    if first:
        mlp.n_classes = len(classes)
        mlp.n_epochs = initial_fit
        mlp.fit(X_chunk_normalized, y_chunk, save_loss=False)
        first = False
        continue

    mlp.partial_fit(X_chunk_normalized, np.array(mapped_y), classes=classes)

    match analysis_type:
        case "weights":
            monitor.add_weights(copy.deepcopy(mlp.weights))
        case "biases":
            monitor.add_weights(copy.deepcopy(mlp.biases))
        case "weights_and_biases":
            monitor.add_weights_and_biases(copy.deepcopy(mlp.weights), copy.deepcopy(mlp.biases))
        case _:
           print("Error! Analysis type not recognized")

monitor.mlp_losses = mlp.losses

monitor.plot()

if loss_chart is not None:
    loss_chart.losses = mlp.losses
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

if isinstance(detector.threshold, float) and detector.min_length == 'auto':
    calibrator = Calibrator(mlp)

    if isinstance(detector, VelocityDetector):
        min_length = calibrator.calibrate_velocity_threshold_given(threshold=detector.threshold)

    if isinstance(detector, EMADetector):
        min_length = calibrator.calibrate_ema_threshold_given(threshold=detector.threshold)

    detector.min_length = min_length

detected_regions = None
detection_chart = None

if isinstance(detector, VelocityDetector):
    velocity = monitor.per_net_analyzer.get_metrics()["velocity"]

    detected_regions = detector.detect(velocity)
    detection_chart = DetectionChart(signal=velocity, detections=detected_regions, threshold=detector.threshold, detector="velocity", save_chart=True)

if isinstance(detector, EMADetector):
    velocity = monitor.per_net_analyzer.get_metrics()["velocity"]
    ema_velocity = monitor.per_net_analyzer.get_metrics()["ema_velocity"]

    detected_regions = detector.detect(velocity, ema_velocity)
    detection_chart = DetectionChart(signal=np.array(velocity) - np.array(ema_velocity), detections=detected_regions, threshold=detector.threshold, detector="ema" ,save_chart=True)

magnitudes_per_net = monitor.quantifier.distance_net(detector.detected_chunks, magnitude_window_size)
magnitudes_per_layer = monitor.quantifier.distance_layers(detector.detected_chunks, magnitude_window_size)

angles_per_net = monitor.quantifier.angle_net(detector.detected_chunks, angle_window_size)
angles_per_layer = monitor.quantifier.angle_layers(detector.detected_chunks, angle_window_size)

detection_chart.plot()

report = ""

report += f"Charts and animations are saved in {SAVING_DIR}\n\n"

report += f"Model\n"

report += f"Random state: {mlp.random_state}\n"
report += f"Batch size: {mlp.batch_size}\n\n"

report += "Optimizer:\n"

report += f"name: {mlp.optimizer.name}\n"
report += f"learning rate: {mlp.optimizer.learning_rate}\n"

try:
    report += f"beta1: {mlp.optimizer.momentum_coefficient_1}\n"
except AttributeError:
    pass

try:
    report += f"beta2: {mlp.optimizer.momentum_coefficient_2}\n"
except AttributeError:
    pass

try:
    report += f"beta1: {mlp.optimizer.momentum_coefficient}\n"
except AttributeError:
    pass

try:
    report += f"beta1: {mlp.optimizer.gamma}\n"
except AttributeError:
    pass

report += "Loss function:\n"
report += f"name: {mlp.loss_fn.name}\n\n"

report += "Regularization:\n"

if mlp.regularization.name == "Empty":
    report += "No regularization\n"
else:
    report += f"name: {mlp.regularization.name}\n"
    report += f"lambda: {mlp.regularization.l}\n"

report += "\n"

report += "Layers:\n"

n_layers = len(mlp.layers)

for n_layer in range(n_layers):
    report += f"Layer {n_layer}:\n"

    activation = mlp.activation_functions[n_layer].name
    neurons = mlp.n_neurons_in_layers[n_layer]
    initializer = mlp.initializers[n_layer].name

    if activation == "linear":
        activation = "softmax"

    report += f"neurons: {neurons} | activation: {activation} | initializer: {initializer}\n"

report += "\n"

report += "Stream\n"

if isinstance(stream, GeneratedStream):
    report += "Stream was generated by stream-learn\n"
    report += f"random_state: {valid_stream.random_state}\n"
    report += f"n_drifts {stream.n_drifts}\n"
    report += f"concept_sigmoid_spacing {stream.concept_sigmoid_spacing}\n"
    report += f"n_chunks {stream.n_chunks}\n"

if isinstance(stream, LoadedStream):
    report += f"Stream was loaded from csv file {stream.path}\n"

report += f"classes: {stream.n_classes}\n"
report += f"chunk size: {stream.chunk_size}\n"

report += "Normalization:\n"

if stream.normalization_method.name == "Empty":
    report += "No chunk normalization\n"

else:
    report += f"name: {stream.normalization_method.name}\n"
    try:
        report += f"alpha: {stream.normalization_method.alpha}\n"
    except AttributeError:
        pass

report += "\n"

report += f"Analysis type (object of analysis): {analysis_type} \n"

report += f"Initial fit chunks: {initial_fit} \n"

report += "\n"

report += "Detector\n"
report += f"threshold: {threshold}\n"
report += f"min_length: {min_length}\n"
report += f"Detected at chunks: {[int(x) for x in detector.detected_chunks if x is not None]}\n"

report += "\n"

report += "Magnitudes:\n"
report += f"Window size: {magnitude_window_size}\n"

n_layers = len(magnitudes_per_layer)
n_detections = len(magnitudes_per_net)

first_line = "  Chunks  |"
net_line = "  Net     |"

for i in range(n_detections):
    first_line += f"    {detector.detected_chunks[i]}    |"
    net_line += f"   {magnitudes_per_net[i]:.3f}   |"

report += f"{first_line}\n"
report += f"{net_line}\n"

for i in range(n_layers):
    layer_line = f"  Layer {i} |"

    for j in range(n_detections):
        layer_line += f"   {magnitudes_per_layer[i][j]:.3f}   |"

    report += f"{layer_line}\n"

report += "\n"

report += "Trajectory angle change \n"
report += f"Window size: {angle_window_size}\n"

first_line = "  Chunks  |"
net_line = "  Net     |"

for i in range(n_detections):
    first_line += f"    {detector.detected_chunks[i]}    |"
    net_line += f"   {angles_per_net[i]:.3f}deg   |"

report += f"{first_line}\n"
report += f"{net_line}\n"

for i in range(n_layers):
    layer_line = f"  Layer {i} |"

    for j in range(n_detections):
        layer_line += f"   {angles_per_layer[i][j]:.3f}deg   |"

    report += f"{layer_line}\n"

report += "\n"

report += "Max v\n"

report += f"{first_line}\n"

line = "  Net     |"

for region in detected_regions:
    line += f"   {np.max(monitor.per_net_analyzer.get_metrics()["velocity"][region[0]:region[-1] + 1]):.3f}   |"

report += f"{line}"

print(report)

with open(SAVING_DIR/'report.txt', 'w') as f:
    f.write(report)

f.close()

exit(0)