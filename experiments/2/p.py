import numpy as np
import scipy.stats as stats

results = np.load("results1.npy")

# 4 x 3 x 5 x 100
# results = np.zeros((len(drift_types), len(optimizers), len(stats_types), amount_per_type))

drift_types = ["none", "abrupt", "gradual", "incremental"]

stats_types = ["mean", "max", "path length", "95percentile"]

optimizers = ["adam", "gd", "gdm"]

alpha = 0.05

for o, optimizer in enumerate(optimizers):

    print(optimizer)

    for s, stat in enumerate(stats_types):
        print(stat)

        shapiro1 = stats.shapiro(results[0, o, s, :])
        shapiro2 = stats.shapiro(results[1, o, s, :])
        shapiro3 = stats.shapiro(results[2, o, s, :])
        shapiro4 = stats.shapiro(results[3, o, s, :])

        print(f"Shapiro | none | {shapiro1.pvalue}")
        print(f"Shapiro | abrupt | {shapiro2.pvalue}")
        print(f"Shapiro | gradual | {shapiro3.pvalue}")
        print(f"Shapiro | incremental | {shapiro4.pvalue}")

        levene = stats.levene(results[0, o, s, :], results[1, o, s, :], results[1, o, s, :], results[1, o, s, :], results[2, o, s, :], results[3, o, s, :])

        print(f"Levene | {levene.pvalue}")