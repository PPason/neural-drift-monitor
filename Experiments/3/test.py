import numpy as np
from scipy import stats

drifts = [3, 5, 7]

drift_types = ["abrupt", "gradual", "incremental"]

# detector x metric x n_drifts x drift type x repetitions
# results = np.zeros((2, 3, len(drifts), len(drift_types), repetitions))

detectors = ["MLP", "ADWIN"]
metrics = ["R", "D1", "D2"]

results = np.load("results_1.npy")

alpha = 0.05/27

for n_drift_type, drift_type in enumerate(drift_types):
    print(drift_type)

    for n_drift, drift in enumerate(drifts):
        print(f"drifts: {drift}")

        for n_metric, metric in enumerate(metrics):
            shapiro_mlp = stats.shapiro(results[0, n_metric, n_drift, n_drift_type, :])
            shapiro_adwin = stats.shapiro(results[1, n_metric, n_drift, n_drift_type, :])

            if shapiro_mlp.pvalue > alpha and shapiro_adwin.pvalue > alpha:
                student = stats.ttest_rel(results[0, n_metric, n_drift, n_drift_type, :], results[1, n_metric, n_drift, n_drift_type, :])

                if student.pvalue < alpha:

                    if np.mean(results[0, n_metric, n_drift, n_drift_type, :]) < np.mean(results[1, n_metric, n_drift, n_drift_type, :]):
                        print(f"MLP górą | {metric} | MLP: {np.mean(results[0, n_metric, n_drift, n_drift_type, :])} | ADWIN: {np.mean(results[1, n_metric, n_drift, n_drift_type, :])}")
                    else:
                        print(f"ADWIN górą | {metric} | MLP: {np.mean(results[0, n_metric, n_drift, n_drift_type, :])} | ADWIN: {np.mean(results[1, n_metric, n_drift, n_drift_type, :])}")

                else:
                    print("Każdy niziną")

            else:
                wilcoxon = stats.wilcoxon(results[0, n_metric, n_drift, n_drift_type, :], results[1, n_metric, n_drift, n_drift_type, :])

                if wilcoxon.pvalue < alpha:

                    if np.mean(results[0, n_metric, n_drift, n_drift_type, :]) < np.mean(results[1, n_metric, n_drift, n_drift_type, :]):
                        print(
                            f"MLP górą | {metric} | MLP: {np.mean(results[0, n_metric, n_drift, n_drift_type, :])} | ADWIN: {np.mean(results[1, n_metric, n_drift, n_drift_type, :])}")
                    else:
                        print(
                            f"ADWIN górą | {metric} | MLP: {np.mean(results[0, n_metric, n_drift, n_drift_type, :])} | ADWIN: {np.mean(results[1, n_metric, n_drift, n_drift_type, :])}")

                else:
                    print("Każdy niziną")

    print()