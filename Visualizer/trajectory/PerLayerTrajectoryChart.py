from matplotlib import pyplot as plt
from Monitor.PerLayer import PerLayer
from Visualizer.trajectory.TrajectoryChart import TrajectoryChart
from save_config import SAVING_DIR

class PerLayerTrajectoryChart(TrajectoryChart, PerLayer):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, save_chart=False, filename="trajectory_per_layer"):
        super().__init__(n_layers, cut_first_n_chunks)
        self.reduced_weights = None
        self.explained_variance = None
        self.weights_inited = False
        self.filename = filename
        self.save_chart = save_chart

    def add_weights(self, weights):
        self.reduced_weights, self.explained_variance = weights[0], weights[1]
        self.n_layers = len(self.reduced_weights)

        for n_layer in range(self.n_layers):
            self.reduced_weights[n_layer] = self.reduced_weights[n_layer][self.cut_first_n_chunks:, :]

    def _create_chart(self):
        self.fig, self.ax = plt.subplots(nrows=1, ncols=self.n_layers, figsize=(10, 10))

        for n_layer in range(self.n_layers):
            self.ax[n_layer].set_title(f"Layer {n_layer}, Weights Trajectory")
            self.ax[n_layer].set_xlabel(f"1st PCA component: {self.explained_variance[n_layer][0] * 100:.3f}%")
            self.ax[n_layer].set_ylabel(f"2nd PCA component: {self.explained_variance[n_layer][1] * 100:.3f}%")

            # red is first
            self.ax[n_layer].scatter(self.reduced_weights[n_layer][0, 0], self.reduced_weights[n_layer][0, 1], c='red', zorder=10)

            self.ax[n_layer].scatter(self.reduced_weights[n_layer][1:, 0], self.reduced_weights[n_layer][1:, 1])

    def plot(self):
        self._create_chart()

        if self.save_chart:
            self.save()

    def save(self):
        self.fig.savefig(fname=f"{SAVING_DIR}/{self.filename}.{self.format}")