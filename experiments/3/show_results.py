import numpy as np

drifts = [3, 5, 7]

drift_types = ["abrupt", "gradual", "incremental"]

# detector x metric x n_drifts x drift type x repetitions
# results = np.zeros((2, 3, len(drifts), len(drift_types), repetitions))

detectors = ["detektor1", "detektor2"]
metrics = ["R", "D1", "D2"]

results = np.load("results_1.npy")

for n_drift_type, drift_type in enumerate(drift_types):
    print(drift_type)

    for n_drift, drift in enumerate(drifts):
        print(f"drifts: {drift}")

        first_line = ""
        for n_metric, metric in enumerate(metrics):
            first_line += f"             {metric}"

        print(first_line)

        for n_detector, detector in enumerate(detectors):
            line = f"{detector}"
            for n_metric, metric in enumerate(metrics):
                line += f"   {np.mean(results[n_detector, n_metric, n_drift, n_drift_type, :]):.3f} ({np.std(results[n_detector, n_metric, n_drift, n_drift_type, :]):.3f})"
            print(line)

        print()