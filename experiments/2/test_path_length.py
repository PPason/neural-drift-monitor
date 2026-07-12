import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

results_pl = np.load("results_pl.npy")

pl_means = np.mean(results_pl, axis=1)
pl_stds = np.std(results_pl, axis=1)

shapiro1 = stats.shapiro(results_pl[0, :])
shapiro2 = stats.shapiro(results_pl[1, :])
shapiro3 = stats.shapiro(results_pl[2, :])

print(shapiro1.pvalue)
print(shapiro2.pvalue)
print(shapiro3.pvalue)

levene = stats.levene(results_pl[0, :], results_pl[1, :], results_pl[2, :])

print(levene.pvalue)

F = stats.f_oneway(results_pl[0, :], results_pl[1, :], results_pl[2, :], equal_var=False)

print(F.pvalue)

res = stats.tukey_hsd(results_pl[0, :], results_pl[1, :], results_pl[2, :], equal_var=False)

print(res)

fig, ax = plt.subplots()

ax.boxplot([results_pl[0, :], results_pl[1, :], results_pl[2, :]])

plt.show()