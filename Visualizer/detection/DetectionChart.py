from matplotlib import pyplot as plt
from Visualizer.Chart import Chart

class DetectionChart(Chart):

    def __init__(self, signal, detections, threshold=None, cut_first_n_chunks=0, save_chart=False, filename="detections"):
        super().__init__()
        self.cut_first_n_chunks = cut_first_n_chunks
        self.save_chart = save_chart
        self.filename = filename
        self.detections = detections
        self.signal = signal
        self.threshold = threshold

    def _create_chart(self):
        self.fig, self.ax = plt.subplots(nrows=1, ncols=1, figsize=(10, 10))

        self.ax.plot(self.signal)

        if self.threshold is not None:
            self.ax.hlines(self.threshold, xmin=0, xmax=len(self.signal), color='r')

        for i in range(len(self.detections)):
            self.ax.axvspan(xmin=self.detections[i][0], xmax=self.detections[i][1], color='r', alpha=0.5)

    def plot(self):
        self._create_chart()

        if self.save_chart:
            self.save()

    def save(self):
        from save_config import SAVING_DIR
        self.fig.savefig(fname=f"{SAVING_DIR}/{self.filename}{self.format}")