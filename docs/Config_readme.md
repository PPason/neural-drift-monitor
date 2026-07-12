# Navigation

-> [Main](../readme.md)

-> [Visualizations](Visualizations_readme.md)

-> [MLP](MLP_readme.md)

-> [Monitor](Monitor_readme.md)

-> [Metrics](Metrics_readme.md)

-> [Detector](Detector_readme.md)

# Config

## Requirements

### model

- random_state - Positive integer. if null then randomized.
- batch_size - positive integer.

optimizer:
- name - "adam", "adamw", "gd", "gdm", "adagrad", "rmsprop".
- lr - positive float.
- beta1 - positive float.
- beta 2 - positive float. Obligatory when adam or adamw is chosen.
- clip_threshold - positive float.
- wd - positive float. Obligatory when adamw is chosen.

regularization:
- name - "l1", "l2".
- lambda - positive float.

If you don't want regularization, use null for both (name and lambda). When using
adamw it set wd instead.

layers:
- n_neurons - positive integer.
- activation - "relu", "leaky_relu", "sigmoid", "softplus", "tanh".
- initializer - "he", "xavier".

Last layer will be set accordingly to stream properties (number of classes).

### stream

- path - path to .csv stream. If null then synthetic stream will be generated.
- normalization_method - "ema", "first_chunk". If you don't want normalization set it to null.
- alpha - positive float. Obligatory when ema is used. 
- n_drifts - positive integer.
- n_chunks - positive integer.
- incremental - boolean,
- concept_sigmoid_spacing - positive integer.
- chunk_size - positive integer.

n_drifts, n_chunks, concept_sigmoid_spacing and chunk_size are obligatory when
path is null. When path is not null these are ignored (but chunk_size is still required).

### report

- delta_t - positive integer.
- show - boolean.
- cut_first_n_chunks - non-negative integer.
- per_net - boolean.
- per_layer - boolean.
- filter - "gaussian", "median", or null if you don't want it.
- filter_attribute - positive float. In case of gaussian - sigma, and median - size.
- kernel_bandwidth - positive float or "auto".
- window_size - amount of chunks to perform kde on.

#### detector
- name - "velocity" or "ema",
- threshold - positive float (or "auto),
- min_length - non-negative integer (or "auto),
- grace_period - non-negative integer,
- detection_moment - "start" or "middle".

You can set threshold="auto" and min_length="auto" to get those numbers
automatically (they are architecture specific).

## Default config

```JSON
{
    "model":{
        "random_state": null,
        "batch_size": 200,
        "optimizer":{
            "name": "adamw",
            "lr": 0.001,
            "beta1": 0.9,
            "beta2": 0.999,
            "clip_threshold": 1.0,
            "wd": 0.001
        },
         "regularization":{
            "name": null,
            "lambda": null
        },
        "layers": [
          {
                "n_neurons": 100,
                "activation": "relu",
                "initializer": "he"
            },
            {
                "n_neurons": 100,
                "activation": "relu",
                "initializer": "he"
            }
        ]
    },
    "stream":{
        "path": null,
        "normalization_method": null,
        "alpha": null,
        "n_drifts": 6,
        "concept_sigmoid_spacing": 999,
        "incremental": false,
        "n_chunks": 1000,
        "chunk_size": 200
    },
    "report":{
        "delta_t": 1,
        "charts":{
            "metric":{
                "show": true,
                "cut_first_n_chunks": 0,
                "per_net": true,
                "per_layer": true,
                "filter": null,
                "filter_attribute": null
            },
            "trajectory":{
                 "show": true,
                 "cut_first_n_chunks": 0,
                 "per_net": true,
                 "per_layer": true
            },
            "heatmap":{
                 "show": true,
                 "kernel_bandwidth": "auto",
                 "per_net": true,
                 "per_layer": true
            },
            "loss":{
                "show": true,
                "cut_first_n_chunks": 0,
                "filter": null,
                "filter_attribute": null
            }
        },
        "animations":{
            "heatmap":{
                 "show": true,
                 "kernel_bandwidth": "auto",
                 "window_size": 100,
                 "per_net": true,
                 "per_layer": true
            }
        },
        "detector":{
            "type": "velocity",
            "threshold": 0.0362863682505776,
            "min_length": 10,
            "grace_period": 50,
            "detection_moment": "start"
        }
    }
}
```