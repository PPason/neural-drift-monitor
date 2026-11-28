# Navigation

-> [Main](../readme.md)

-> [Visualizations](Visualizations_readme.md)

-> [MLP](MLP_readme.md)

-> [Monitor](Monitor_readme.md)

-> [Metrics](Metrics_readme.md)

-> [Detector](Detector_readme.md)

# Config

## Requirements

### Model

- random_state - Positive integer. if null then randomized.
- batch_size - positive integer.

optimizer:
- name - "adam", "gd", "gdm".
- lr - positive float.
- beta1 - positive float.
- beta 2 - positive float. Obligatory when adam is chosen.
- clip_threshold - positive float.

regularization:
- name - "l1", "l2".
- lambda - positive float.

If you don't want regularization, use null for both (name and lambda).

layers:
- n_neurons - positive integer.
- activation - "relu", "leaky_relu", "sigmoid", "softplus", "tanh".
- initializer - "he", "xavier".

Last layer will be set accordingly to stream properties (number of classes).

### Stream

- path - path to .csv stream. If null then synthetic stream will be generated.
- normalization_method - "ema", "first_chunk". If you don't want normalization set it to null.
- alpha - positive float. Obligatory when ema is used. 
- n_drifts - positive integer.
- n_chunks - positive integer.
- incremental - boolean,
- concept_sigmoid_spacing - positive integer.
- chunk_size - positive integer.
- random_state - Positive integer. if null then randomized.

n_drifts, n_chunks, concept_sigmoid_spacing and chunk_size are obligatory when
path is null. When path is not null these are ignored (but chunk_size is still required).

### Report

- analysis_type - "weights, "biases", "weights_and_biases".
- initial_fit - non-negative integer, how many epochs should be performed using first chunk. It won't be included in later analysis.
- delta_t - positive integer.
- show - boolean.
- cut_first_n_chunks - non-negative integer.
- per_net - boolean.
- per_layer - boolean.
- filter - "gaussian", "median", or null if you don't want it.
- filter_attribute - positive float. In case of gaussian - sigma, and median - size.
- kernel_bandwidth - positive float, "silverman" or "scott".
- kernel_bandwidth_layers - positive float, "silverman" or "scott". Use list 
with elements amount equal to layers amount.
- window_size - amount of chunks to perform kde on.

#### detector
- name - "velocity" or "ema",
- threshold - positive float (or "auto),
- min_length - non-negative integer (or "auto),
- grace_period - non-negative integer,
- detection_moment - "start", "middle" or "max".

### quantifier
- window_size_magnitude - positive integer
- window_size_angle - positive integer

You can set threshold="auto" and min_length="auto" to get those numbers
automatically (they are architecture specific).

## Default config

```JSON
{
    "model":{
        "random_state": null,
        "batch_size": 200,
        "optimizer":{
            "name": "adam",
            "lr": 0.001,
            "beta1": 0.9,
            "beta2": 0.999,
            "clip_threshold": 1.0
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
            }
        ]
    },
    "stream":{
        "path": null,
        "normalization_method": null,
        "alpha": null,
        "random_state": null,
        "n_drifts": 3,
        "concept_sigmoid_spacing": 999,
        "incremental": false,
        "n_chunks": 500,
        "chunk_size": 200
    },
    "report":{
        "type": "weights",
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
                 "every_nth": 1,
                 "per_net": true,
                 "per_layer": true,
                 "type": "2d"
            },
            "direction_trajectory":{
                 "show": true,
                 "cut_first_n_chunks": 0,
                 "every_nth": 1,
                 "per_net": true,
                 "per_layer": true
            },
            "heatmap":{
                 "show": true,
                 "kernel_bandwidth": "silverman",
                 "kernel_bandwidth_layers": ["silverman", "silverman"],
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
                 "kernel_bandwidth": "silverman",
                 "kernel_bandwidth_layers": ["silverman", "silverman"],
                 "window_size": 50,
                 "per_net": true,
                 "per_layer": true
            }
        },
        "detector":{
            "type": "ema",
            "threshold": 0.0,
            "min_length": 17,
            "grace_period": 0,
            "detection_moment": "max"
        },
        "quantifier":{
            "window_size_magnitude": 50,
            "window_size_angle": 50
        }
    }
}
```