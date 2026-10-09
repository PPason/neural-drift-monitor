from strlearn.streams import StreamGenerator
from Streams.Stream import Stream

class GeneratedStream(Stream):

    def __init__(self, n_drifts=3, chunk_size=200, n_chunks=1000, concept_sigmoid_spacing=999, incremental=False, n_classes=2, random_state=None, normalization_method=None):
        super().__init__()
        self.n_drifts = n_drifts
        self.chunk_size = chunk_size
        self.n_chunks = n_chunks
        self.incremental = incremental
        self.concept_sigmoid_spacing = concept_sigmoid_spacing
        self.n_classes = n_classes
        self.normalization_method = normalization_method
        self.random_state = random_state

    def get_classes(self):
        return [x for x in range(self.n_classes)]

    def get_stream(self):
        stream = StreamGenerator(n_drifts=self.n_drifts,
                               chunk_size=self.chunk_size,
                               n_chunks=self.n_chunks,
                               concept_sigmoid_spacing=self.concept_sigmoid_spacing,
                               incremental=self.incremental,
                               n_classes=self.n_classes,
                               random_state=self.random_state)

        self.random_state = stream.random_state

        return stream