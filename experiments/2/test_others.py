import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

results = np.load("results.npy")

# 3 x 2 x 2 x 100
# drift type x metric x variant x stream

# drift type ->
# 0 - no drift
# 1 - abrupt
# 2 - gradual

# metric ->
# 0 - velocity
# 1 - acceleration
# 2 - ema_velocity

# variant ->
# 0 - mean = mean(metric)
# 1 - max = max(metric)

# stream -> 100

drift_types = ["none", "abrupt", "gradual"]

stats_types = ["mean", "max"]

metrics_names = ["velocity", "acceleration", "ema_velocity"]

for i in range(results.shape[0]):
    for j in range(results.shape[1]):
        for k in range(results.shape[2]):
            r = results[i, j, k, :]
            shapiro = stats.shapiro(r)
            print(f"{drift_types[i]} {metrics_names[j]} {stats_types[k]} {shapiro.pvalue} {np.mean(r)} {np.std(r)}")