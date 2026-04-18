import numpy as np

from nn.MLP import MLP

X = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [1, 1, 1]])
y = np.array([1,0,1,0]).reshape(-1, 1)

#print(X.shape)

mlp = MLP(0.01, 100, 'gd')

mlp.add_layer(64, 'relu', 'he')
mlp.add_layer(32, 'relu', 'he')
mlp.add_layer(16, 'relu', 'he')
mlp.add_layer(1, 'sigmoid', 'xavier')

mlp.submit(X)

#mlp.show_layers()

#mlp.show_shapes()

#print(mlp._forward(X))
mlp._forward(X)
mlp._backward(y.T)