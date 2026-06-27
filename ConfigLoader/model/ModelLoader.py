from ConfigLoader.Error import Error
from ConfigLoader.model.BatchSizeLoader import BatchSizeLoader
from ConfigLoader.model.LayersLoader import LayersLoader
from ConfigLoader.model.OptimizerLoader import OptimizerLoader
from ConfigLoader.model.RandomStateLoader import RandomStateLoader
from ConfigLoader.model.RegularizationLoader import RegularizationLoader
from nn.MLP import MLP
from nn.activation.ReLU import ReLU
from nn.initializer.He import He
from nn.optimizer.Adam import Adam

class ModelLoader:

    def __init__(self):
        self.model = None
        self.batch_size_loader = BatchSizeLoader()
        self.random_state_loader = RandomStateLoader()
        self.regularization_loader = RegularizationLoader()
        self.optimizer_loader = OptimizerLoader()
        self.layers_loader = LayersLoader()

    def load_default_model(self):
        mlp = MLP(batch_size=200)

        mlp.add_optimizer(Adam())

        mlp.add_layer(100, ReLU(), He())
        mlp.add_layer(100, ReLU(), He())

        return mlp

    def load_model(self, model_config):
        try:
            batch_size = model_config["batch_size"]
            batch_size = self.batch_size_loader.load_batch_size(batch_size)
        except KeyError:
            batch_size = self.batch_size_loader.load_default_batch_size()
        except TypeError:
            batch_size = self.batch_size_loader.load_default_batch_size()
        except ValueError:
            raise Error("Batch_size has to be a positive integer")

        try:
            random_state = model_config["random_state"]
            random_state = self.random_state_loader.load_random_state(random_state)
        except KeyError:
            random_state = self.random_state_loader.load_default_random_state()
        except TypeError:
            random_state = self.random_state_loader.load_default_random_state()
        except ValueError:
            raise Error("Random seed has to be a positive integer")

        try:
            regularization = model_config["regularization"]
            regularization = self.regularization_loader.load_regularization(regularization)
        except KeyError as e:
            regularization = self.regularization_loader.load_default_regularization()
        except NameError as e:
            raise Error(str(e))
        except TypeError as e:
            raise Error(str(e))
        except ValueError as e:
            raise Error(str(e))

        try:
            optimizer = model_config["optimizer"]
            optimizer = self.optimizer_loader.load_optimizer(optimizer)
        except KeyError as e:
            optimizer = self.optimizer_loader.load_default_optimizer()
        except TypeError as e:
            raise Error(str(e))
        except ValueError as e:
            raise Error(str(e))

        try:
            layers = model_config["layers"]
            layers = self.layers_loader.load_layers(layers)
        except TypeError:
            raise Error(str(e))
        except KeyError as e:
            layers = self.layers_loader.load_default_layers()
        except ValueError as e:
            raise Error(str(e))

        mlp = MLP(random_state=random_state, batch_size=batch_size)

        mlp.add_optimizer(optimizer)
        mlp.add_regularization(regularization)

        for layer in layers:
            mlp.add_layer(layer[0], layer[1], layer[2])

        return mlp