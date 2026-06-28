class RandomStateValidator:

    def validate_random_state(self, random_state):
        if random_state is None:
            return True

        if not isinstance(random_state, int):
            raise ValueError("random_state has to be a positive integer or null")

        if random_state < 1:
            raise ValueError("random_state has to be a positive integer or null")

        return True