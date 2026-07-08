from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation
from Monitor.PerLayer import PerLayer
from Visualizer.kde.heatmap.WeightsHeatMapAnimation import WeightsHeatMapAnimation
from save_config import SAVING_DIR

class PerLayerWeightsHeatMapAnimation(WeightsHeatMapAnimation, PerLayer):

    def __init__(self, n_layers=None, window_size=100, cut_first_n_chunks=0, kernel_bandwidth='auto', save_animation=False, filename="heatmap_animation"):
        super().__init__(n_layers, window_size, cut_first_n_chunks, kernel_bandwidth)
        self.animation = None
        self.save_animation = save_animation
        self.filename = filename
        self.density = None
        self.used_kernel_bandwidth = None
        self.min_maxes = None

    def add_weights(self, weights):
        self.density, self.used_kernel_bandwidth, self.min_maxes = weights[0], weights[1], weights[2]
        self.n_layers = len(self.density)

    def _update(self, frame):
        for n_layer in range(self.n_layers):
            self.fig.suptitle(f"Density | chunks {frame * self.window_size} - {(frame + 1) * self.window_size}")
            self.ax[n_layer].imshow(self.density[n_layer][frame].T, origin='lower', cmap='hot', extent=self.min_maxes[n_layer])
            self.ax[n_layer].set_title(f"Layer {n_layer} | bandwidth {self.used_kernel_bandwidth[n_layer]:.3f}")

    def plot(self):
        self.fig, self.ax = plt.subplots(nrows=1, ncols=self.n_layers, figsize=(10, 10))

        self.animation = FuncAnimation(self.fig, self._update, frames=int(len(self.density[0])), interval=1000, blit=False)

        if self.save_animation:
            self.save()

    def save(self):
        self.animation.save(f"{SAVING_DIR}/{self.filename}.{self.format}", writer='pillow', fps=2)