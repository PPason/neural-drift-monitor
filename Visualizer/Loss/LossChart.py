import numpy as np
from matplotlib import pyplot as plt
from Visualizer.Chart import Chart

class LossChart(Chart):

    def __init__(self, losses, cut_first_n_chunks=0, save_chart=False, filename="loss", show=True):
        super().__init__(cut_first_n_chunks, show=show)
        self.losses = losses
        self.filename = filename
        self.save_chart = save_chart

        self.fig, self.ax = plt.subplots(nrows=1, ncols=1, figsize=(10, 10))

    def plot(self):
        self.ax.set(xlabel='N Chunk', ylabel='Loss')
        self.ax.set_title('Loss')

        self.ax.plot(np.arange(self.cut_first_n_chunks, len(self.losses)), self.losses[self.cut_first_n_chunks:])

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