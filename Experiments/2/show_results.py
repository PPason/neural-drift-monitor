import numpy as np

results = np.load("results2.npy")

# 4 x 3 x 5 x 100
# results = np.zeros((len(drift_types), len(optimizers), len(stats_types), amount_per_type))

drift_types = ["none", "abrupt", "gradual", "incremental"]

stats_types = ["mean", "max", "path length", "95percentile"]

optimizers = ["adam", "gd", "gdm"]

for o, optimizer in enumerate(optimizers):

    print(optimizer)

    header = ""

    for stat_type in stats_types:
        header += f"   {stat_type}"

    print(header)

    for d, drift in enumerate(drift_types):

        line = f"{drift}"

        for s, stat in enumerate(stats_types):

            line += f"   {np.mean(results[d, o, s, :]):.3f} ({np.std(results[d, o, s, :]):.3f})"

        print(line)

    print()