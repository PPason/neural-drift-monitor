import numpy as np
from nn.activation.LeakyReLU import LeakyReLU
from nn.activation.ReLU import ReLU
from nn.activation.Sigmoid import Sigmoid
from nn.activation.Softplus import Softplus
from nn.activation.Tanh import Tanh
from nn.regularization.Empty import Empty
from nn.regularization.Lasso import Lasso
from nn.regularization.Ridge import Ridge

activations = [ReLU(), LeakyReLU(), Sigmoid(), Tanh(), Softplus()]
regs = [Lasso(), Ridge(), Empty()]

results = np.load("grad_check_multi.npy")

# results_mean = np.mean(np.load("grad_check_multi.npy"), axis=0)
# results_std = np.std(np.load("grad_check_multi.npy"), axis=0)

print("                             Warstwa 1       Warstwa 2")
print("Aktywacja - Regularyzacja - wagi - biasy - wagi - biasy")

for n_a, activation in enumerate(activations):

    for n_r, reg in enumerate(regs):

        print(f"{activation.name} | {reg.name} | {np.max(results[:, n_a, n_r, 0, 0])} | {np.max(results[:, n_a, n_r, 0, 1])} | {np.max(results[:, n_a, n_r, 1, 0])} | {np.max(results[:, n_a, n_r, 1, 1])}")