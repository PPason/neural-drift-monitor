import numpy as np
import scipy
import scikit_posthocs

results = np.load("results2.npy")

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

        kruskal = scipy.stats.kruskal(results[0, o, s, :], results[1, o, s, :],  results[2, o, s, :],  results[3, o, s, :])
        print(f"Kruskal p | {kruskal.pvalue}")

        if kruskal.pvalue < alpha:
            dunn = scikit_posthocs.posthoc_dunn([results[0, o, s, :], results[1, o, s, :],  results[2, o, s, :],  results[3, o, s, :]], p_adjust='bonferroni')
            # print(dunn)

            dunn_p = dunn.to_numpy()

            for i in range(len(drift_types)):
                for j in range(i+1, len(drift_types)):

                    if dunn_p[i, j] < alpha:
                        print(f"Różnica między {drift_types[i]} {np.mean(results[i, o, s, :]):.3f} ({np.std(results[i, o, s, :]):.3f}), a {drift_types[j]} {np.mean(results[j, o, s, :]):.3f} ({np.std(results[j, o, s, :]):.3f})")

                    else:
                        print(f"Brak różnic między {drift_types[i]} {np.mean(results[i, o, s, :]):.3f} ({np.std(results[i, o, s, :]):.3f}), a {drift_types[j]} {np.mean(results[j, o, s, :]):.3f} ({np.std(results[j, o, s, :]):.3f})")