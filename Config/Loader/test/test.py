import copy

from matplotlib import pyplot as plt

from Config.Loader.ConfigLoader import ConfigLoader
from Config.Validator.ConfigValidator import ConfigValidator

path = "../../../config.json"

validator = ConfigValidator()

validated_config = validator.validate_config(path)

if validated_config is None:
    print("Config validation failed")
    exit(0)

loader = ConfigLoader()

mlp, stream, raport = loader.load_config(validated_config)

monitor = raport[0]
loss_chart = raport[1]

n_chunks = stream.n_chunks
n_classes = stream.n_classes

classes = [x for x in range(n_classes)]

stream = stream.get_stream()

for n_chunk in range(n_chunks):
    X_chunk, y_chunk = stream.get_chunk()

    mlp.partial_fit(X_chunk, y_chunk, classes=classes)
    monitor.add_weights(copy.deepcopy(mlp.weights))

monitor.plot()

if loss_chart is not None:
    loss_chart.errors = mlp.errors
    loss_chart.plot()

plt.show()