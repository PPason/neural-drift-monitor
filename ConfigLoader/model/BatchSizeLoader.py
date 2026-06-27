class BatchSizeLoader:

    def __init__(self):
        pass

    def load_batch_size(self, batch_size):
        if not isinstance(batch_size, int):

            # default batch size
            if batch_size == "":
                return self.load_default_batch_size()

            raise ValueError("Batch_size has to be a positive integer")

        batch_size = int(batch_size)

        if batch_size < 1:
            raise ValueError("Batch_size has to be a positive integer")

        return batch_size

    def load_default_batch_size(self):
        print("Default batch size (200) will be used")
        return 200