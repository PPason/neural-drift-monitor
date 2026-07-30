from Streams.GeneratedStream import GeneratedStream
from Streams.LoadedStream import LoadedStream
from Streams.utils.EMA import EMA
from Streams.utils.Empty import Empty
from Streams.utils.FirstChunk import FirstChunk

class StreamLoader:

    def __init__(self):
        self.stream = None

    def _load_normalization_method(self, stream_dict):
        normalization_method = stream_dict['normalization_method']
        alpha = stream_dict['alpha']

        if normalization_method is None:
            return Empty()

        if normalization_method == "ema":
            return EMA(alpha)

        if normalization_method == "first_chunk":
            return FirstChunk()

        return None

    def _load_generated(self, stream_dict):
        n_drifts = stream_dict['n_drifts']
        n_chunks = stream_dict['n_chunks']
        chunk_size = stream_dict['chunk_size']
        incremental = stream_dict['incremental']
        concept_sigmoid_spacing = stream_dict['concept_sigmoid_spacing']
        random_state = stream_dict['random_state']

        normalization_method = self._load_normalization_method(stream_dict)

        return GeneratedStream(n_drifts=n_drifts,
                               n_chunks=n_chunks,
                               chunk_size=chunk_size,
                               concept_sigmoid_spacing=concept_sigmoid_spacing,
                               incremental=incremental,
                               normalization_method=normalization_method,
                               random_state=random_state)

    def _load_loaded(self, stream_dict):
        path = stream_dict['path']
        chunk_size = stream_dict['chunk_size']

        normalization_method = self._load_normalization_method(stream_dict)

        stream = LoadedStream(path=path,
                            chunk_size=chunk_size,
                            normalization_method=normalization_method)

        stream.get_classes()

        return stream

    def load_stream(self, stream_dict):
        path = stream_dict['path']

        if path is None:
            return self._load_generated(stream_dict)

        else:
            return self._load_loaded(stream_dict)