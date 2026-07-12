# Navigation

-> [Main](../readme.md)

-> [MLP](MLP_readme.md)

-> [Visualizations](Visualizations_readme.md)

-> [Metrics](Metrics_readme.md)

-> [Config](Config_readme.md)

-> [Metrics](Metrics_readme.md)

# Detector

Both detectors are post-hotc detectors. Their role is to detect abnormal behaviour
in velocity metric. It is done by comparing threshold with proper metric.

`Keep in mind that velocity scale depends on amount of parameters in model`

## Velocity based

```python3
detector = VelocityDetector(threshold, min_length=10, grace_period=0)
```

```pyton3
velocity = monitor.analyzers[0].get_metrics()["velocity"][delta_t+1:]

signal = np.array(velocity)
```

## EMA Velocity and Velocity based

```python3
detector = EMADetector(threshold, min_length=10, grace_period=0)
```

```pyton3
velocity = monitor.analyzers[0].get_metrics()["velocity"][delta_t+1:]
ema_velocity = monitor.analyzers[0].get_metrics()["ema_velocity"][delta_t+1:]

signal = np.array(velocity) - np.array(ema_velocity)
```

# Calibrator

Role of calibrator is to set threshold and min_length automatically. It is done
by generating 10 streams without concept drift. Then first 50 chunks are cut
(to eliminate initial velocity spike caused by randomized parameters). Then proper
metrics are stored (velocity and/or ema velocity). After that 99th percentile is calculated and set as threshold.
Additionally, min_length as 99th percentile of metric > threshold is calculated.
Min_length is minimum length of region where metric > threshold.

```python3
calibrator = Calibrator(model, iterations=10, n_chunks=500, percentile=99, warmup=50))
```