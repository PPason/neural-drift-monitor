import copy
import numpy as np
from strlearn.streams import StreamGenerator
from Monitor.Monitor import Monitor
from PostHocDetector.EMADetector import EMADetector
from nn.MLP import MLP
from nn.activation.Linear import Linear
from nn.activation.ReLU import ReLU
from nn.activation.Sigmoid import Sigmoid
from nn.initializer.He import He
from nn.initializer.Xavier import Xavier
from nn.loss.BinaryCrossEntropy import BinaryCrossEntropy
from nn.loss.SoftmaxCrossEntropy import SoftmaxCrossEntropy
from nn.optimizer.Adam import Adam
from ADWIN import ADWIN

def metrics(ground_truth, detections):
    ground_truth = np.array(ground_truth)
    detections = np.array(detections)

    n = len(detections)
    m = len(ground_truth)

    R = np.abs(m / n - 1)

    D1_mins = [np.min(np.abs(ground_truth - d)) for d in detections]
    D2_mins = [np.min(np.abs(detections - d)) for d in ground_truth]

    D1 = np.sum(D1_mins) / n

    D2 = np.sum(D2_mins) / m

    return R, D1, D2

def create_mlp(random_state=70):
    mlp = MLP(batch_size=200, random_state=random_state)

    mlp.add_optimizer(Adam())
    mlp.add_loss_function(SoftmaxCrossEntropy())

    mlp.add_layer(100, ReLU(), He())
    mlp.add_layer(2, Linear(), Xavier())

    return mlp

def create_monitor(delta_t=1):
    return Monitor([], [], delta_t=delta_t)

n_chunks = 500

drifts = [3, 5, 7]

drift_types = ["abrupt", "gradual", "incremental"]

repetitions = 50

# detector x metric x n_drifts x drift type x repetitions
results = np.zeros((2, 3, len(drifts), len(drift_types), repetitions))

detections = np.empty((2, len(drifts), len(drift_types), repetitions), dtype=object)

ground_truths = np.empty((len(drifts), len(drift_types), repetitions), dtype=object)

for r in range(repetitions):

    for d, drift in enumerate(drifts):

        for d_t, drift_type in enumerate(drift_types):

            stream = None

            match drift_type:
                case "abrupt":
                    stream = StreamGenerator(n_chunks=n_chunks, chunk_size=200, n_drifts=drift, concept_sigmoid_spacing=999)
                case "gradual":
                    stream = StreamGenerator(n_chunks=n_chunks, chunk_size=200, n_drifts=drift, concept_sigmoid_spacing=5)
                case "incremental":
                    stream = StreamGenerator(n_chunks=n_chunks, chunk_size=200, n_drifts=drift, concept_sigmoid_spacing=5, incremental=True)

            mlp = create_mlp()
            monitor = create_monitor()
            adwin = ADWIN()

            first_chunk = True

            for n_chunk in range(n_chunks):
                X_chunk, y_chunk = stream.get_chunk()

                if first_chunk:
                    first_chunk = False
                    mlp.partial_fit(X_chunk, y_chunk, classes=[0, 1])
                    monitor.add_weights(copy.deepcopy(mlp.weights))
                    continue

                predictions = mlp.predict(X_chunk)

                adwin.feed(X_chunk, y_chunk, predictions)

                mlp.partial_fit(X_chunk, y_chunk, classes=[0,1])
                monitor.add_weights(copy.deepcopy(mlp.weights))

            detector_mlp = EMADetector(threshold=0, min_length=17, grace_period=0)

            detector_mlp.detect(np.array(monitor.analyzers[0].get_metrics()["velocity"]), np.array(monitor.analyzers[0].get_metrics()["ema_velocity"]))
            detections_mlp = detector_mlp.detected_chunks

            detections_adwin = [i+1 for i, val in enumerate(adwin.drift) if val == 2]

            spacing_between_drifts = round(n_chunks/drift)
            ground_truth = np.array([spacing_between_drifts * (i + 0.5) for i in range(drift)]).astype(int)

            results[0, 0, d, d_t, r], results[0, 1, d, d_t, r], results[0, 2, d, d_t, r] = metrics(ground_truth, detections_mlp)
            results[1, 0, d, d_t, r], results[1, 1, d, d_t, r], results[1, 2, d, d_t, r] = metrics(ground_truth, detections_adwin)

            detections[0, d, d_t, r] = np.array(detections_mlp)
            detections[1, d, d_t, r] = np.array(detections_adwin)

            ground_truths[d, d_t, r] = ground_truth

save = False

if save:
    np.save("results_1.npy", results)
    np.save("detections_1.npy", detections)
    np.save("ground_truth_1.npy", ground_truths)