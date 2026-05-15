from matplotlib import pyplot as plt

from Visualizer.trajectory.TrajectoryChart import TrajectoryChart
import numpy as np

class PerNetTrajectoryChart(TrajectoryChart):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, method='pca'):
        super().__init__(n_layers, cut_first_n_chunks, method)
        self.weights = None

        self.fig, self.ax = plt.subplots(nrows=1, ncols=1, figsize=(10, 10))

    def _dimensionality_reduction(self, weights):
        return self.dimensionality_reductor.fit_transform(weights)

    def _flatten(self, weights):
        return np.concatenate([x.ravel() for x in weights])

    def add_weights(self, weights):
            if self.weights is None:
                self.weights = np.array(self._flatten(weights))
            else:
                self.weights = np.vstack((self.weights, self._flatten(weights)))

    def _create_chart(self):
        reduced_weights = self._dimensionality_reduction(self.weights)

        self.ax.set_title("Weights Trajectory")
        self.ax.plot(reduced_weights[:, 0], reduced_weights[:, 1])

    def plot(self):
        self._create_chart()

    def save(self, filename="PerNetTrajectoryChart.png", path="images/trajectories"):
        self.fig.savefig(fname=f"../../{path}/{filename}")