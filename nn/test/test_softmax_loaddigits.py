import numpy as np
from matplotlib import pyplot as plt
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

from nn.MLP import MLP
from nn.activation.LeakyReLu import LeakyReLu
from nn.activation.Linear import Linear
from nn.activation.ReLu import ReLu
from nn.initializer.He import He
from nn.initializer.Xavier import Xavier
from nn.loss.SoftmaxCrossEntropy import SoftmaxCrossEntropy
from nn.optimizer.Adam import Adam
from nn.optimizer.GradientDescentMomentum import GradientDescentMomentum
from nn.regularization.Ridge import Ridge

from sklearn.model_selection import RepeatedStratifiedKFold

from sklearn.decomposition import PCA

digits = load_digits()

X = digits.data
y = digits.target

n_classes = np.unique(y).shape[0]

#n_classes_counts = np.unique(y,  return_counts=True)

#print(n_classes_counts
#print(n_classes)

rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=2)
rskf.get_n_splits()

accuracies = []
accuracies1 = []

errors = []

n_epochs = 50

for i, (train_index, test_index) in enumerate(rskf.split(X, y)):
    X_train = X[train_index]
    y_train = y[train_index]
    X_test = X[test_index]
    y_test = y[test_index]

    scaler = StandardScaler()
    X_test = scaler.fit_transform(X_test)
    X_train = scaler.transform(X_train)

    mlp = MLP(n_epochs=n_epochs)

    mlp.add_layer(64, LeakyReLu(), He())
    mlp.add_layer(n_classes, Linear(), Xavier())

    mlp.add_optimizer(Adam(learning_rate=0.01))
    mlp.add_regularization(Ridge(0.0001))
    mlp.add_loss_function(SoftmaxCrossEntropy())

    predictions = mlp.fit(X_train, y_train).predict(X_test)
    accuracies.append(accuracy_score(y_test, predictions))
    errors.append(mlp.errors)

    #print(confusion_matrix(y_test, predictions))

mean = np.mean(accuracies)
std = np.std(accuracies)
errors = np.mean(errors, axis=0)

fig, ax = plt.subplots()

ax.plot(np.arange(n_epochs), errors)

print(f"Mean: {mean}, std: {std}")

plt.show()