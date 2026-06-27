class RandomStateLoader:

    def __init__(self):
        pass

    def load_random_state(self, random_state):
        if not isinstance(random_state, int):

            # default random state
            if random_state is None:
                return self.load_default_random_state()

            raise ValueError("Random state has to be a positive integer")

        random_state = int(random_state)

        if random_state < 1:
            raise ValueError("Random state has to be a positive integer")

        return random_state

    def load_default_random_state(self):
        print("Default random state (None) will be used (randomized)")
        return None