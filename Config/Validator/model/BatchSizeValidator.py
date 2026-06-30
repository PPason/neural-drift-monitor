class BatchSizeValidator:

    def validate_batch_size(self, batch_size):
        if batch_size is None:
            raise TypeError("Batch size cannot be None")

        if not isinstance(batch_size, int):
            raise ValueError("Batch_size has to be a positive integer")

        if batch_size < 1:
            raise ValueError("Batch_size has to be a positive integer")

        return True