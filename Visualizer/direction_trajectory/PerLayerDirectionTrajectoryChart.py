import copy
from matplotlib import pyplot as plt
from Visualizer.PerLayer import PerLayer
from Visualizer.direction_trajectory.DirectionTrajectoryChart import DirectionTrajectoryChart

class PerLayerDirectionTrajectoryChart(DirectionTrajectoryChart, PerLayer):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, every_nth=1, save_chart=False, filename="direction_trajectory_per_layer", show=True):
        super().__init__(n_layers=n_layers, cut_first_n_chunks=cut_first_n_chunks, every_nth=every_nth, show=show)
        self.reduced_weights = None
        self.explained_variance = None
        self.filename = filename
        self.save_chart = save_chart
        self.figs = []

    def add_weights(self, weights):
        self.reduced_weights, self.explained_variance = copy.deepcopy(weights[0]), weights[1]
        self.n_layers = len(self.reduced_weights)

        for n_layer in range(self.n_layers):
            self.reduced_weights[n_layer] = self.reduced_weights[n_layer][self.cut_first_n_chunks:, :]
            self.reduced_weights[n_layer] = self.reduced_weights[n_layer][::self.every_nth, :]

    def _create_chart(self):
        for n_layer in range(self.n_layers):
            fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(10, 10))

            self.figs.append(fig)

            ax.set_title(f"Layer {n_layer}, Direction Trajectory")
            ax.set_xlabel(f"1st PCA component: {self.explained_variance[n_layer][0] * 100:.3f}%")
            ax.set_ylabel(f"2nd PCA component: {self.explained_variance[n_layer][1] * 100:.3f}%")

            ax.scatter(self.reduced_weights[n_layer][:, 0], self.reduced_weights[n_layer][:, 1], c=range(len(self.reduced_weights[n_layer])), cmap="viridis", s=30)

    def plot(self):
        self._create_chart()

        try:
            if self.save_chart:
                self.save()

            if self.show:
                plt.show()
        finally:
            for n_layer in range(self.n_layers):
                plt.close(self.figs[n_layer])

    def save(self):
        from save_config import SAVING_DIR
        for n_layer in range(self.n_layers):
            self.figs[n_layer].savefig(fname=f"{SAVING_DIR}/{self.filename}{n_layer}{self.format}")