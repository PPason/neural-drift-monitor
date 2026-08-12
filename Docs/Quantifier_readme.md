# Navigation

-> [Main](../readme.md)

-> [MLP](MLP_readme.md)

-> [Visualizations](Visualizations_readme.md)

-> [Metrics](Metrics_readme.md)

-> [Config](Config_readme.md)

-> [Detector](Detector_readme.md)

# Quantifier

Performs PCA, KDE. Calculates Hellinger distance and angle between chosen
trajectory point. It has access to class - QuantifierHistory which stores
PCA of weights and PCA of weights differences.

## PCA

Principal Component Analysis from sci-kit learn.

```python
def pca(self, data):
    pca = PCA(n_components=2)

    return pca.fit_transform(data), pca.explained_variance_ratio_
```

## KDE

Implementation from scit-kit learn. Performs kernel density estimation on given data.
Based on grid.

```python
def kde(self, data, kernel_bandwidth='silverman', min_max=None):
    if min_max is None:
        x_min, x_max = data[:, 0].min() - 1, data[:, 0].max() + 1
        y_min, y_max = data[:, 1].min() - 1, data[:, 1].max() + 1

        xx, yy = np.meshgrid(
            np.linspace(x_min, x_max, 100),
            np.linspace(y_min, y_max, 100)
        )

        grid = np.c_[xx.ravel(), yy.ravel()]

    else:
        x_min, x_max = min_max[0], min_max[1]
        y_min, y_max = min_max[2], min_max[3]

        xx, yy = np.meshgrid(
            np.linspace(x_min, x_max, 100),
            np.linspace(y_min, y_max, 100)
        )

        grid = np.c_[xx.ravel(), yy.ravel()]

    kde = KernelDensity(kernel='gaussian', bandwidth=kernel_bandwidth)

    kde.fit(data)
    log_density = kde.score_samples(grid)

    return np.exp(log_density).reshape(xx.shape), kde.bandwidth_, [x_min, x_max, y_max, y_min]
```

## Hellinger distance

Firstly, density has to be calculated then hellinger distance can be obtained.
In order to simplify and to make sure that both estimated densities were
obtained using the same kernel bandwidth - kde and hellinger were
merged into 1 function.

```python
    def hellinger_distance_kde(self, data1, data2, kernel_bandwidth='silverman'):
        if len(data1) == 0 or len(data2) == 0:
            return np.nan

        all_data = np.vstack([data1, data2])

        x_min, x_max = all_data[:, 0].min() - 1, all_data[:, 0].max() + 1
        y_min, y_max = all_data[:, 1].min() - 1, all_data[:, 1].max() + 1

        xx, yy = np.meshgrid(
            np.linspace(x_min, x_max, 100),
            np.linspace(y_min, y_max, 100)
        )

        grid = np.c_[xx.ravel(), yy.ravel()]

        kde = KernelDensity(kernel='gaussian', bandwidth=kernel_bandwidth)

        kde.fit(all_data)

        kde1 = KernelDensity(kernel='gaussian', bandwidth=kde.bandwidth_)
        kde2 = KernelDensity(kernel='gaussian', bandwidth=kde.bandwidth_)

        kde1.fit(data1)
        kde2.fit(data2)

        log_density1 = kde1.score_samples(grid)
        log_density2 = kde2.score_samples(grid)

        density1 = np.exp(log_density1)
        density2 = np.exp(log_density2)

        dx = xx[0, 1] - xx[0, 0]
        dy = yy[1, 0] - yy[0, 0]

        return np.sqrt(0.5 * np.sum((np.sqrt(density1) - np.sqrt(density2))**2) * dx * dy)
```

## Angle

Angle between average of n trajectory points. The windows size and middle point is 
set by user.

Trajectory which is result of PCA (2 components) of weights is splitted into
2 parts.

```python
directions1 = self.history.history_diff_pca_net[start:n_chunk]
directions2 = self.history.history_diff_pca_net[n_chunk:end, :]
```

After that in order to obtain 2 vectors average is calculated

```python
avg_directions1 = np.mean(directions1, axis=0)
avg_directions2 = np.mean(directions2, axis=0)
```

In order to make sure that both vectors have lengths equal 1, they are
divided by their norms.

```python
direction1 = avg_directions1/np.linalg.norm(avg_directions1)
direction2 = avg_directions2/np.linalg.norm(avg_directions2)
```

It is really handy because when vectors have length equals to 1 then

$$
dot = cos(\theta)
$$

$$
cross = sin(\theta)
$$

After that cross and dot product are calculated.

$$
\vec{u} \cdot \vec{v} = u_x \cdot v_x + u_y \cdot y_y
$$

$$
\vec{u} \times \vec{v} = u_x \cdot v_y - v_y \cdot u_x
$$

```python
cross = direction1[0] * direction2[1] - direction1[1] * direction2[0]
dot = np.dot(direction1, direction2)
```

Finally, angle is obtained by using arctan2 function with cross and dot arguments.
Arctan2 function is able to chose quadrant correctly because it doesn't
divde inputs like arctan does. Therefore it is not mistaken half of time.

```python
angle = np.arctan2(cross, dot)
```

$$
\theta = arctan2(sin(\theta), cos(\theta))
$$

```python
directions1 = self.history.history_diff_pca_net[start:n_chunk]
directions2 = self.history.history_diff_pca_net[n_chunk:end, :]

avg_directions1 = np.mean(directions1, axis=0)
avg_directions2 = np.mean(directions2, axis=0)

direction1 = avg_directions1/np.linalg.norm(avg_directions1)
direction2 = avg_directions2/np.linalg.norm(avg_directions2)

cross = direction1[0] * direction2[1] - direction1[1] * direction2[0]
dot = np.dot(direction1, direction2)

angle = np.arctan2(cross, dot)
```

## QuantifierHistory

QuntifierHistory is a class which is a attribute of Quantifier. It
stores results of PCA on weights and PCA on difference of weights.
It exists because PCA of weights is used a lot of times.

Monitor is responsible for putting those PCA into QuantifierHistory. It
does it in plot method.

```python
def plot(self):
    if not self._inited:
        return None

    pca_net, var_net = self.quantifier.pca(self.weights_history.history_normalized_net)
    pca_layers, var_layers = [], []

    pca_net_diff, var_net_diff = self.quantifier.pca(np.diff(self.weights_history.history_normalized_net, axis=0))
    pca_layers_diff, var_layers_diff = [], []

    for n_layer in range(self.weights_history.n_layers):
        pca, var = self.quantifier.pca(self.weights_history.history_layers[n_layer])
        pca_layers.append(pca)
        var_layers.append(var)

        pca_diff, var_diff = self.quantifier.pca(np.diff(self.weights_history.history_layers[n_layer], axis=0))
        pca_layers_diff.append(pca_diff)
        var_layers_diff.append(var_diff)

    self.quantifier.history.put_pca_net(pca_net, var_net)
    self.quantifier.history.put_pca_layer(pca_layers, var_layers)

    self.quantifier.history.put_pca_diff_net(pca_net_diff, var_net_diff)
    self.quantifier.history.put_pca_diff_layer(pca_layers_diff, var_layers_diff)

...
```

Quantifier history stores them as attributes:

```python
self.history_pca_layers = ...
self.history_pca_net = ...

self.history_diff_pca_net = ...
self.history_diff_pca_layers = ...

self.pca_variance_layers = ...
self.pca_variance_net = ...

self.pca_variance_diff_layers = ...
self.pca_variance_diff_net = ...
```