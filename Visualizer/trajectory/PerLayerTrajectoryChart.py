import copy
import numpy as np
from matplotlib import pyplot as plt
from Visualizer.PerLayer import PerLayer
from Visualizer.trajectory.TrajectoryChart import TrajectoryChart

class PerLayerTrajectoryChart(TrajectoryChart, PerLayer):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, every_nth=1, type='2d', save_chart=False, filename="trajectory_per_layer"):
        super().__init__(n_layers=n_layers, cut_first_n_chunks=cut_first_n_chunks, every_nth=every_nth, type=type)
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

    def _create_chart_2d(self):
        for n_layer in range(self.n_layers):
            fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(10, 10))

            self.figs.append(fig)

            ax.set_title(f"Layer {n_layer}, Weights Trajectory")
            ax.set_xlabel(f"1st PCA component: {self.explained_variance[n_layer][0] * 100:.3f}%")
            ax.set_ylabel(f"2nd PCA component: {self.explained_variance[n_layer][1] * 100:.3f}%")

            if self.loss is None:
                ax.scatter(self.reduced_weights[n_layer][:, 0], self.reduced_weights[n_layer][:, 1])

            else:
                image = ax.scatter(self.reduced_weights[n_layer][:, 0], self.reduced_weights[n_layer][:, 1], c=np.array(self.loss)[::self.every_nth])
                fig.colorbar(image, ax=ax)

    def _create_chart_3d(self):
        for n_layer in range(self.n_layers):
            fig = plt.figure()
            ax = plt.axes(projection='3d')

            self.figs.append(fig)

            ax.set_title(f"Layer {n_layer}, Weights Trajectory")
            ax.set_xlabel(f"1st PCA component: {self.explained_variance[n_layer][0] * 100:.3f}%")
            ax.set_ylabel(f"2nd PCA component: {self.explained_variance[n_layer][1] * 100:.3f}%")
            ax.set_zlabel(f"Loss")

            ax.plot3D(self.reduced_weights[n_layer][:, 0], self.reduced_weights[n_layer][:, 1], np.array(self.loss)[::self.every_nth])

    def plot(self):
        if self.type == '2d':
            self._create_chart_2d()

        elif self.type == '3d':
            self._create_chart_3d()

        if self.save_chart:
            self.save()

    def save(self):
        from save_config import SAVING_DIR
        for n_layer in range(self.n_layers):
            self.figs[n_layer].savefig(fname=f"{SAVING_DIR}/{self.filename}{n_layer}{self.format}")