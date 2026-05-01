import numpy as np
import matplotlib.pyplot as plt

X = np.linspace(-5,5,100)
y_sigmoid = 1/(1 + np.exp(-X))
y_relu = np.maximum(0, X)
y_softplus = np.log(1 + np.exp(X))
y_tanh = (np.exp(X) - np.exp(-X))/(np.exp(X) + np.exp(-X))
y_leaky_relu = np.maximum(X * 0.01, X)

fig, ax = plt.subplots()

#ax.plot(X, y_sigmoid, label="sigmoid")
ax.plot(X, y_relu, label="relu")
ax.plot(X, y_softplus, label="softplus")
#ax.plot(X, y_tanh, label="tanh")
ax.plot(X, y_leaky_relu, label="leaky_relu")

ax.legend()
ax.set_title('Comparison')
ax.set(xlabel='X', ylabel='Y')

#fig.savefig('comparison.png')
plt.show()