from matplotlib import pyplot as plt
from sklearn.decomposition import PCA
from Monitor.PerNet import PerNet
from Visualizer.trajectory.TrajectoryChart import TrajectoryChart

class PerNetTrajectoryChart(TrajectoryChart, PerNet):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, save_chart=False, filename="trajectory_per_net"):
        super().__init__(n_layers, cut_first_n_chunks)
        self.weights = None
        self.filename = filename
        self.save_chart = save_chart

        self.fig, self.ax = plt.subplots(nrows=1, ncols=1, figsize=(10, 10))

    def _dimensionality_reduction(self, weights):
        pca = PCA(n_components=2)

        return pca.fit_transform(weights[self.cut_first_n_chunks:])

    def add_weights(self, weights):
           self.weights = weights["weights_history"]

    def _create_chart(self):
        reduced_weights = self._dimensionality_reduction(self.weights)

        self.ax.set_title("Weights Trajectory")
        self.ax.plot(reduced_weights[:, 0], reduced_weights[:, 1])

    def plot(self):
        self._create_chart()

        if self.save_chart:
            self.save()

    def save(self):
        self.fig.savefig(fname=f"../../{self.path}/{self.filename}{self.format}")