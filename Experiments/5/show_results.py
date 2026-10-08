import numpy as np

# rep x mlp_type x drift_type x drifts_amount x metric
# 20 x 2 x 3 x 7 x 7

results = np.load("results.npy")

results_mean = np.nanmean(results, axis=0)
results_std = np.nanstd(results, axis=0)

print(results.shape)

type = "normal"

results_mean = results_mean[1, :, :, :]
results_std = results_std[1, :, :, :]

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