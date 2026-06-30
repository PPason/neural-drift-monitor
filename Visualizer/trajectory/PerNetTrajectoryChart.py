from matplotlib import pyplot as plt
from sklearn.decomposition import PCA
from Monitor.PerNet import PerNet
from Visualizer.trajectory.TrajectoryChart import TrajectoryChart
from save_config import SAVING_DIR

class PerNetTrajectoryChart(TrajectoryChart, PerNet):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, save_chart=False, filename="trajectory_per_net"):
        super().__init__(n_layers, cut_first_n_chunks)
        self.weights = None
        self.filename = filename
        self.save_chart = save_chart

    def _dimensionality_reduction(self, weights):
        pca = PCA(n_components=2)

        return pca.fit_transform(weights[self.cut_first_n_chunks:]), pca.explained_variance_ratio_

    def add_weights(self, weights):
           self.weights = weights["weights_history"]

    def _create_chart(self):
        self.fig, self.ax = plt.subplots(nrows=1, ncols=1, figsize=(10, 10))

        reduced_weights, explained_variance_ratio = self._dimensionality_reduction(self.weights)

        self.ax.set_title("Weights Trajectory")
        self.ax.set_xlabel(f"1st PCA component: {explained_variance_ratio[0]*100:.3f}")
        self.ax.set_ylabel(f"2nd PCA component: {explained_variance_ratio[1]*100:.3f}")

        # red is first
        self.ax.scatter(reduced_weights[0, 0], reduced_weights[0, 1], c='red', zorder=10)

        self.ax.scatter(reduced_weights[1:, 0], reduced_weights[1:, 1])

    def plot(self):
        self._create_chart()

        if self.save_chart:
            self.save()

    def save(self):
        self.fig.savefig(fname=f"{SAVING_DIR}/{self.filename}.{self.format}")