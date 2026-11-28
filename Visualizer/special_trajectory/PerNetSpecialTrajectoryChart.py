import copy
import numpy as np
from matplotlib import pyplot as plt
from Visualizer.PerNet import PerNet
from Visualizer.special_trajectory.SpecialTrajectoryChart import SpecialTrajectoryChart

class PerNetSpecialTrajectoryChart(SpecialTrajectoryChart, PerNet):

    def __init__(self, n_layers=None, cut_first_n_chunks=0, every_nth=1, save_chart=False, filename="special_trajectory_per_net", show=True):
        super().__init__(n_layers=n_layers, cut_first_n_chunks=cut_first_n_chunks, every_nth=every_nth, show=show)
        self.reduced_weights = None
        self.explained_variance = None
        self.filename = filename
        self.save_chart = save_chart

    def add_weights(self, weights):
        self.reduced_weights, self.explained_variance = copy.deepcopy(weights[0]), weights[1]
        self.reduced_weights = self.reduced_weights[self.cut_first_n_chunks:, :]
        self.reduced_weights = self.reduced_weights[::self.every_nth, :]

    def _create_chart(self):
        self.fig, self.ax = plt.subplots(figsize=(10, 10))

        self.ax.set_title("Special Weights Trajectory")
        self.ax.set_xlabel(f"1st PCA component: {self.explained_variance[0]*100:.3f}%")
        self.ax.set_ylabel(f"2nd PCA component: {self.explained_variance[1]*100:.3f}%")

        if self.loss is None:
            self.ax.scatter(self.reduced_weights[:, 0], self.reduced_weights[:, 1])

        else:
            image = self.ax.scatter(self.reduced_weights[:, 0], self.reduced_weights[:, 1], c=np.array(self.loss)[::self.every_nth])
            self.fig.colorbar(image, ax=self.ax)

    def plot(self):
        self._create_chart()

        try:
            if self.save_chart:
                self.save()

            if self.show:
                plt.show()
        finally:
            plt.close(self.fig)

    def save(self):
        from save_config import SAVING_DIR
        self.fig.savefig(fname=f"{SAVING_DIR}/{self.filename}{self.format}")