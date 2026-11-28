import copy
import numpy as np
from Monitor.Monitor import Monitor
from PostHocDetector.EMADetector import EMADetector
from nn.MLP import MLP
from nn.activation.Linear import Linear
from nn.activation.ReLU import ReLU
from nn.initializer.He import He
from nn.initializer.Xavier import Xavier
from nn.loss.SoftmaxCrossEntropy import SoftmaxCrossEntropy
from nn.optimizer.Adam import Adam
from strlearn.streams import StreamGenerator

def create_mlp_normal(random_state=123123141):
    mlp = MLP(batch_size=200, random_state=random_state)

    mlp.add_optimizer(Adam())
    mlp.add_loss_function(SoftmaxCrossEntropy())

    mlp.add_layer(100, ReLU(), He())
    mlp.add_layer(2, Linear(), Xavier())

    return mlp

def create_mlp_super_init(n_epochs=50, random_state=123123141):
    mlp = MLP(batch_size=200, random_state=random_state, n_epochs=n_epochs)

    mlp.add_optimizer(Adam())
    mlp.add_loss_function(SoftmaxCrossEntropy())

    mlp.add_layer(100, ReLU(), He())
    mlp.add_layer(2, Linear(), Xavier())

    return mlp

def create_monitor(delta_t=1):
    return Monitor([], [], delta_t=delta_t)

drift_types = ["abrupt", "gradual", "incremental"]
drift_amounts = [1, 2, 3, 4, 5, 6, 7]
reps = 20

# rep x mlp_type x drift_type x drifts_amount x metric
# 20 x 2 x 3 x 7 x 7

# rep: repetitions of each mlp_type x drift_type x drifts_amount

# mlp_type:
# 1) normal
# 2) with initial fit

# drift type:
# 1) abrupt
# 2) gradual
# 3) incremental

# drifts amount: 1, 2, 3, 4, 5, 6, 7

# metric:
# avg(len)
# avg(max)
# avg(p)
# avg(ascent_slope)
# avg(descent_slope)
# avg(constant_descent_percentage)
# D

results = np.full((reps, 2, len(drift_types), len(drift_amounts), 7), np.nan)
random_sates_mlp = np.zeros((reps, len(drift_types), len(drift_amounts)))
random_sates_stream = np.zeros((reps, len(drift_types), len(drift_amounts)))

n_chunks = 400
batch_size = 200

save = False

for n_dt, drift in enumerate(drift_types):
    for n_da, drift_amount in enumerate(drift_amounts):
        for r in range(reps):
            mlp_random_state = np.random.randint(0, 10000000)

            mlp_normal = create_mlp_normal(random_state=mlp_random_state)
            mlp_initial_fit = create_mlp_super_init(random_state=mlp_random_state)

            monitor_normal = create_monitor()
            monitor_initial_fit = create_monitor()
            monitors = [monitor_normal, monitor_initial_fit]

            stream_random_state = np.random.randint(0, 10000000)

            if save:
                random_sates_mlp[r, n_dt, n_da] = mlp_random_state
                random_sates_stream[r, n_dt, n_da] = stream_random_state

            match drift:
                case "abrupt":
                    stream = StreamGenerator(n_chunks=n_chunks, chunk_size=batch_size, n_drifts=drift_amount, concept_sigmoid_spacing=999, random_state=stream_random_state)
                case "gradual":
                    stream = StreamGenerator(n_chunks=n_chunks, chunk_size=batch_size, n_drifts=drift_amount, concept_sigmoid_spacing=5, random_state=stream_random_state)
                case "incremental":
                    stream = StreamGenerator(n_chunks=n_chunks, chunk_size=batch_size, n_drifts=drift_amount, concept_sigmoid_spacing=5, incremental=True, random_state=stream_random_state)

            first = True

            for n_chunk in range(n_chunks):
                X_chunk, y_chunk = stream.get_chunk()

                mlp_normal.partial_fit(X_chunk, y_chunk, [0, 1])
                monitor_normal.add_weights(copy.deepcopy(mlp_normal.weights))

                if first:
                    mlp_initial_fit.n_classes = 2
                    mlp_initial_fit.fit(X_chunk, y_chunk)
                    first = False
                    continue

                mlp_initial_fit.partial_fit(X_chunk, y_chunk, [0, 1])
                monitor_initial_fit.add_weights(copy.deepcopy(mlp_initial_fit.weights))

            detector_normal = EMADetector(0.0, min_length=17, grace_period=0)
            detections_normal = detector_normal.detect(
                np.array(monitor_normal.per_net_analyzer.get_metrics()["velocity"]),
                np.array(monitor_normal.per_net_analyzer.get_metrics()["ema_velocity"]))

            detector_initial_fit = EMADetector(0.0, min_length=17, grace_period=0)
            detections_initial_fit = detector_initial_fit.detect(
                np.array(monitor_initial_fit.per_net_analyzer.get_metrics()["velocity"]),
                np.array(monitor_initial_fit.per_net_analyzer.get_metrics()["ema_velocity"]))

            detections = [detections_normal, detections_initial_fit]

            for i, detection_type in enumerate(detections):
                signal = np.array(monitors[i].per_net_analyzer.get_metrics()["velocity"]) - np.array(monitors[i].per_net_analyzer.get_metrics()["ema_velocity"])

                p = []
                l = []
                m = []
                ascent_slope = []
                descent_slope = []
                constant_descent_percentage = []

                if len(detection_type) == 0:
                    continue

                for d in detection_type:
                    sub_signal = signal[d[0]:d[1]]

                    p.append((np.argmax(sub_signal)) / (len(sub_signal)))
                    l.append(len(sub_signal))
                    m.append(np.max(sub_signal))

                    max_index = np.argmax(sub_signal)

                    sub_signal_diff_ascent = np.diff(sub_signal[:max_index])

                    if len(sub_signal_diff_ascent) == 0:
                        ascent_slope.append(np.nan)
                    else:
                        ascent_slope.append(np.mean(sub_signal_diff_ascent))

                    sub_signal_diff_descent = np.diff(sub_signal[max_index:])

                    if len(sub_signal_diff_descent) == 0:
                        descent_slope.append(np.nan)
                        constant_descent_percentage.append(np.nan)
                    else:
                        descent_slope.append(np.mean(sub_signal_diff_descent))
                        constant_descent_percentage.append(len(np.where(sub_signal_diff_descent > 0)) / len(sub_signal_diff_descent))

                results[r, i, n_dt, n_da, 0] = np.mean(l)
                results[r, i, n_dt, n_da, 1] = np.mean(m)
                results[r, i, n_dt, n_da, 2] = np.mean(p)
                results[r, i, n_dt, n_da, 3] = np.nanmean(ascent_slope)
                results[r, i, n_dt, n_da, 4] = np.nanmean(descent_slope)
                results[r, i, n_dt, n_da, 5] = np.nanmean(constant_descent_percentage)
                results[r, i, n_dt, n_da, 6] = len(detection_type)/drift_amount

if save:
    np.save("results.npy", results)
    np.save("random_states_mlp.npy", random_sates_mlp)
    np.save("random_states_stream.npy", random_sates_stream)