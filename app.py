import copy
import numpy as np
from matplotlib import pyplot as plt
from Config.Loader.ConfigLoader import ConfigLoader
from Config.Validator.ConfigValidator import ConfigValidator
from pathlib import Path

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
# detector report[2]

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

plt.show()