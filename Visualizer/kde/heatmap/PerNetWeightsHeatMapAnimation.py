from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation
from Visualizer.PerNet import PerNet
from Visualizer.kde.heatmap.WeightsHeatMapAnimation import WeightsHeatMapAnimation

class PerNetWeightsHeatMapAnimation(WeightsHeatMapAnimation, PerNet):

    def __init__(self, n_layers=None, window_size=100, cut_first_n_chunks=0, kernel_bandwidth='silverman', save_animation=False, filename="heatmap_animation", show=True):
        super().__init__(n_layers, window_size, cut_first_n_chunks, kernel_bandwidth, show=show)
        self.animation = None
        self.save_animation = save_animation
        self.filename = filename
        self.density = None
        self.coordinates = None
        self.used_kernel_bandwidth = None

    def add_weights(self, weights):
        self.density, self.used_kernel_bandwidth, self.coordinates = weights[0], weights[1], weights[2]

    def _update(self, frame):
        self.ax.imshow(self.density[frame].T, origin='lower', cmap='hot')
        self.ax.set_title(f"Density | chunks {frame*self.window_size} - {(frame+1)*self.window_size} | bandwidth {self.used_kernel_bandwidth:.3f}")

    def plot(self):
        self.fig, self.ax = plt.subplots(nrows=1, ncols=1, figsize=(10, 10))
        self.ax.set_title(f"Density")

        self.animation = FuncAnimation(self.fig, self._update, frames=int(len(self.density)), interval=1000, blit=False)

        try:
            if self.save_animation:
                self.save()

            if self.show:
                plt.show()
        finally:
            plt.close(self.fig)

    def save(self):
        from save_config import SAVING_DIR
        self.animation.save(f"{SAVING_DIR}/{self.filename}{self.format}", writer='pillow', fps=2)