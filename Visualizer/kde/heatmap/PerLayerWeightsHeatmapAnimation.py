from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation
from Visualizer.PerLayer import PerLayer
from Visualizer.kde.heatmap.WeightsHeatMapAnimation import WeightsHeatMapAnimation

class PerLayerWeightsHeatMapAnimation(WeightsHeatMapAnimation, PerLayer):

    def __init__(self, n_layers=None, window_size=100, cut_first_n_chunks=0, kernel_bandwidth='silverman', save_animation=False, filename="heatmap_animation", show=True):
        super().__init__(n_layers, window_size, cut_first_n_chunks, kernel_bandwidth, show=show)
        self.animation = None
        self.save_animation = save_animation
        self.filename = filename
        self.density = None
        self.used_kernel_bandwidth = None
        self.min_maxes = None
        self.animations = []
        self.figs = []
        self.axes = []

    def add_weights(self, weights):
        self.density, self.used_kernel_bandwidth, self.min_maxes = weights[0], weights[1], weights[2]
        self.n_layers = len(self.density)

    def _update(self, frame, n_layer):
        self.figs[n_layer].suptitle(f"Density | chunks {frame * self.window_size} - {(frame + 1) * self.window_size}")
        self.axes[n_layer].imshow(self.density[n_layer][frame].T, origin='lower', cmap='hot', extent=self.min_maxes[n_layer])
        self.axes[n_layer].set_title(f"Layer {n_layer} | bandwidth {self.used_kernel_bandwidth[n_layer]:.3f}")

    def plot(self):
        for n_layer in range(self.n_layers):
            fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(10, 10))
            animation = FuncAnimation(fig, self._update, frames=int(len(self.density[0])), fargs=(n_layer,), interval=1000, blit=False)

            self.figs.append(fig)
            self.axes.append(ax)
            self.animations.append(animation)

        try:
            if self.save_animation:
                self.save()

            if self.show:
                plt.show()
        finally:
            for n_layer in range(self.n_layers):
                plt.close(self.figs[n_layer])

    def save(self):
        from save_config import SAVING_DIR
        for n_layer in range(self.n_layers):
            self.animations[n_layer].save(f"{SAVING_DIR}/{self.filename}{n_layer}{self.format}", writer='pillow', fps=2)