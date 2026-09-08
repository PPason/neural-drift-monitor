import csv

import numpy as np

# rep x mlp_type x drift_type x drifts_amount x metric
# 20 x 2 x 3 x 7 x 7

results = np.load("results.npy")

results_mean = np.nanmean(results, axis=0)
results_std = np.nanstd(results, axis=0)

print(results.shape)

type = "normal"

results_mean = results_mean[0, :, :, :]
results_std = results_std[0, :, :, :]

drift_types = ["abrupt", "gradual", "incremental"]
drift_amounts = [1, 2, 3, 4, 5, 6, 7]
metrics = ["len", "max", "p", "skip", "skip", "skip", "D"]

for n_dt, drift_type in enumerate(drift_types):
    print(drift_type)

    for n_da, drift_amount in enumerate(drift_amounts):
        print(drift_amount)

        for n_m, metric in enumerate(metrics):
            if metric == "skip":
                continue
            print(f"{metric} {results_mean[n_dt, n_da, n_m]:.3f} ({results_std[n_dt, n_da, n_m]:.3f})")

drift_type_to_save = ["Drift type", "sudden", "gradual", "incremental"]
metrics_to_save = []

save = False

if save:
    for n_dt, drift_type in enumerate(drift_types):
        for n_m, metric in enumerate(metrics):
            if metric == "skip":
                continue

            m_to_save = []

            for n_da, drift_amount in enumerate(drift_amounts):
                m_to_save.append(f"{results_mean[n_dt, n_da, n_m]:.3f} ({results_std[n_dt, n_da, n_m]:.3f})")

            metrics_to_save.append(m_to_save)

for n_dt, drift_type in enumerate(drift_types):
    to_save_metrics = metrics_to_save[n_dt*4:(n_dt+1)*4]

    with open(f"{type}_{drift_type}.csv", "w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow([*drift_amounts])

        for row in to_save_metrics:
            writer.writerow(row)