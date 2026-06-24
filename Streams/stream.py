import numpy as np
import strlearn as sl

def get_amount_of_classes(path):

    stream = sl.streams.CSVParser(path, n_chunks=1)

    _, y_batch = stream.get_chunk()

    unique_classes = np.unique(y_batch)

    return len(unique_classes)