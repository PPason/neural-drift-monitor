from copy import deepcopy
import numpy as np
from strlearn.streams import StreamGenerator
from Monitor.Monitor import Monitor

class Calibrator:

    def __init__(self, model, iterations=10, n_chunks=1000, percentile=99, warmup=100):
        self.model = deepcopy(model)
        self.iterations = iterations
        self.n_chunks = n_chunks
        self.warmup = warmup
        self.percentile = percentile

    def calibrate_ema(self):
        signal = []

        for i in range(self.iterations):
            stream = StreamGenerator(n_chunks=self.n_chunks,
                                     n_classes=self.model.layers[-1].weights.shape[1],
                                     n_features=self.model.layers[0].weights.shape[0],
                                     n_informative=int(0.8*self.model.layers[0].weights.shape[0]),
                                     n_drifts=0,
                                     chunk_size=self.model.batch_size)

            model = deepcopy(self.model)

            delta_t = 1
            monitor = Monitor([], [], delta_t)

            for n_chunk in range(self.n_chunks):
                X_chunk, y_chunk = stream.get_chunk()

                model.partial_fit(X_chunk, y_chunk, classes=[0, 1])
                monitor.add_weights(deepcopy(model.weights))

            velocities = monitor.per_net_analyzer.get_metrics()["velocity"][delta_t+1:]
            ema_velocities = monitor.per_net_analyzer.get_metrics()["ema_velocity"][delta_t+1:]

            signal.extend(np.array(velocities) - np.array(ema_velocities))

        threshold = np.percentile(signal, self.percentile)
        region_length = self._calibrate_region_length(detections=signal > threshold, percentile=self.percentile)

        return threshold, region_length

    def calibrate_velocity(self):
        signal = []

        for i in range(self.iterations):
            stream = StreamGenerator(n_chunks=self.n_chunks,
                                     n_classes=self.model.layers[-1].weights.shape[1],
                                     n_features=self.model.layers[0].weights.shape[0],
                                     n_informative=int(0.8 * self.model.layers[0].weights.shape[0]),
                                     n_drifts=0,
                                     chunk_size=self.model.batch_size)

            model = deepcopy(self.model)

            delta_t = 1
            monitor = Monitor([], [], delta_t)

            for n_chunk in range(self.n_chunks):
                X_chunk, y_chunk = stream.get_chunk()

                model.partial_fit(X_chunk, y_chunk, classes=[0, 1])
                monitor.add_weights(deepcopy(model.weights))

            velocities = monitor.per_net_analyzer.get_metrics()["velocity"][delta_t+1+self.warmup:]

            signal.extend(velocities)

        threshold = np.percentile(signal, self.percentile)
        region_length = self._calibrate_region_length(detections=signal > threshold, percentile=self.percentile)

        return threshold, region_length

    def calibrate_ema_threshold_given(self, threshold):
        signal = []

        for i in range(self.iterations):
            stream = StreamGenerator(n_chunks=self.n_chunks,
                                     n_classes=self.model.layers[-1].weights.shape[1],
                                     n_features=self.model.layers[0].weights.shape[0],
                                     n_informative=int(0.8 * self.model.layers[0].weights.shape[0]),
                                     n_drifts=0,
                                     chunk_size=self.model.batch_size)

            model = deepcopy(self.model)

            delta_t = 1
            monitor = Monitor([], [], delta_t)

            for n_chunk in range(self.n_chunks):
                X_chunk, y_chunk = stream.get_chunk()

                model.partial_fit(X_chunk, y_chunk, classes=[0, 1])
                monitor.add_weights(deepcopy(model.weights))

            velocities = monitor.per_net_analyzer.get_metrics()["velocity"][delta_t + 1:]
            ema_velocities = monitor.per_net_analyzer.get_metrics()["ema_velocity"][delta_t + 1:]

            signal.extend(np.array(velocities) - np.array(ema_velocities))

        region_length = self._calibrate_region_length(detections=np.array(signal) > threshold, percentile=self.percentile)

        return region_length

    def calibrate_velocity_threshold_given(self, threshold):
        signal = []

        for i in range(self.iterations):
            stream = StreamGenerator(n_chunks=self.n_chunks,
                                     n_classes=self.model.layers[-1].weights.shape[1],
                                     n_features=self.model.layers[0].weights.shape[0],
                                     n_informative=int(0.8 * self.model.layers[0].weights.shape[0]),
                                     n_drifts=0,
                                     chunk_size=self.model.batch_size)

            model = deepcopy(self.model)

            delta_t = 1
            monitor = Monitor([], [], delta_t)

            for n_chunk in range(self.n_chunks):
                X_chunk, y_chunk = stream.get_chunk()

                model.partial_fit(X_chunk, y_chunk, classes=[0, 1])
                monitor.add_weights(deepcopy(model.weights))

            velocities = monitor.per_net_analyzer.get_metrics()["velocity"][delta_t + 1 + self.warmup:]

            signal.extend(velocities)

        region_length = self._calibrate_region_length(detections=np.array(signal) > threshold, percentile=self.percentile)

        return region_length

    def _calibrate_region_length(self, detections, percentile):
        regions = []
        region = []

        for i in range(len(detections)):
            if detections[i] == 1:
                region.append(i)

            else:
                if len(region) >= 1:
                    regions.append(region)
                region = []

        if len(region) > 0:
            regions.append(region)

        regions_lengths = []

        for i in range(len(regions)):
            start = regions[i][0]
            end = regions[i][-1]

            regions_lengths.append(end - start + 1)

        return np.percentile(regions_lengths, percentile)