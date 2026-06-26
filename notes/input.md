```JSON
{
    "model":{
        random_state: "",
        batch_size: "",
        optimizer:{
            name: "",
            lr: "",
            beta1: "",
            beta2: ""
        },
        regularization:{
            name: "",
            lambda: ""
        },
           "layers": [
            {
                "n_neurons": "",
                "activation": "",
                "initializer": ""
            },
            {
                "n_neurons": "",
                "activation": "",
                "initializer": ""
            }
        ]
    },
    "stream":{
        normalization: "",
        alpha: "",
        path: "" jezeli puste ->
        n_drifts: "",
        sigmoid_concept_spacing: "",
        n_chunks: "",
        chunk_size: ""
    },
    "raport":{
        delta_t: "",
        charts:{
            metrics:{
                show: "",
                cut_first_n_chunks: "",
                per_net: "",
                per_layer: "",
                filter: "",
                filter_attribute: ""
            },
            norms:{
                show: "",
                 cut_first_n_chunks: "",
                 per_net: "",
                 per_layer: ""
            },
            trajectory:{
                 show: "",
                 cut_first_n_chunks: "",
                 per_net: "",
                 per_layer: ""
            },
            heatmaps:{
                 show: "",
                 cut_first_n_chunks: "",
                 per_net: "",
                 per_layer: ""
            },
            loss:{
                show: "",
                cut_first_n_chunks: "",
                filter: "",
                filter_attribute: ""
            }
        },
        animations:{
            heatmaps:{
                 show: "",
                 cut_first_n_chunks: "",
                 per_net: "",
                 per_layer: ""
            }
        }
    }
}
```