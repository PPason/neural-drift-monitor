from nn.MLP import MLP
from nn.activation.LeakyReLU import LeakyReLu
from nn.activation.Linear import Linear
from nn.activation.ReLU import ReLU
from nn.activation.Sigmoid import Sigmoid
from nn.activation.Softplus import Softplus
from nn.activation.Tanh import Tanh
from nn.initializer.He import He
from nn.initializer.Xavier import Xavier
from nn.loss.BinaryCrossEntropy import BinaryCrossEntropy
from nn.loss.SoftmaxCrossEntropy import SoftmaxCrossEntropy
from nn.optimizer.AdaGrad import AdaGrad
from nn.optimizer.Adam import Adam
from nn.optimizer.AdamW import AdamW
from nn.optimizer.GradientDescent import GradientDescent
from nn.optimizer.GradientDescentMomentum import GradientDescentMomentum
from nn.optimizer.RMSprop import RMSprop
from nn.regularization.Empty import Empty
from nn.regularization.Lasso import Lasso
from nn.regularization.Ridge import Ridge

class ModelLoader:

    def __init__(self):
        self.model = None

    def _update_model_dict(self, model_dict, loss_function, n_classes):
        if loss_function.name == "BinaryCrossEntropy":
            model_dict.update({"loss_function": "bce"})

            layers = model_dict["layers"]

            layers.append({
                "n_neurons": 1,
                "activation": "sigmoid",
                "initializer": "xavier"
            })

            model_dict.update({"layers": layers})

        if loss_function.name == "CrossEntropyWithSoftmax":
            model_dict.update({"loss_function": "ce"})

            layers = model_dict["layers"]

            layers.append({
                "n_neurons": n_classes,
                "activation": "softmax",
                "initializer": "xavier"
            })

            model_dict.update({"layers": layers})

    def _load_loss_function(self, n_classes):
        loss_function = None

        if n_classes == 2:
            loss_function = BinaryCrossEntropy()
            self.model.add_layer(1, Sigmoid(), Xavier())
            self.model.add_loss_function(loss_function)
        else:
            loss_function = SoftmaxCrossEntropy()
            self.model.add_layer(n_classes, Linear(), Xavier())
            self.model.add_loss_function(loss_function)

        return loss_function

    def load_model(self, model_dict, n_classes):
        batch_size = model_dict['batch_size']
        random_state = model_dict['random_state']

        self.model = MLP(batch_size=batch_size, random_state=random_state)

        optimizer = model_dict["optimizer"]

        match optimizer["name"]:
            case 'adam':
                self.model.add_optimizer(Adam(learning_rate=optimizer["lr"],
                                              momentum_coefficient_1=optimizer['beta1'],
                                              momentum_coefficient_2=optimizer['beta2'],
                                              clip_threshold=optimizer['clip_threshold']))
            case 'adamw':
                self.model.add_optimizer(AdamW(learning_rate=optimizer['lr'],
                                               momentum_coefficient_1=optimizer['beta1'],
                                               momentum_coefficient_2=optimizer['beta2'],
                                               clip_threshold=optimizer['clip_threshold'],
                                               weight_decay=optimizer['wd']))
            case 'gd':
                self.model.add_optimizer(GradientDescent(learning_rate=optimizer['lr'],
                                                         clip_threshold=optimizer['clip_threshold']))
            case 'gdm':
                self.model.add_optimizer(GradientDescentMomentum(learning_rate=optimizer['lr'],
                                                                 momentum_coefficient=optimizer['beta1'],
                                                                 clip_threshold=optimizer['clip_threshold']))
            case 'rmsprop':
                self.model.add_optimizer(RMSprop(learning_rate=optimizer['lr'],
                                                 clip_threshold=optimizer['clip_threshold'],
                                                 gamma=optimizer['beta1']))
            case 'adagrad':
                self.model.add_optimizer(AdaGrad(learning_rate=optimizer['lr'],
                                                 clip_threshold=optimizer['clip_threshold']))

        regularization = model_dict['regularization']

        if optimizer["name"] != "adamw":

            reg_name = regularization["name"]
            reg_lambda = regularization["lambda"]

            if reg_name is None and reg_lambda is None:
                self.model.add_regularization(Empty())

            else:
                match reg_name:
                    case "l1":
                        self.model.add_regularization(Lasso(reg_lambda))
                    case "l2":
                        self.model.add_regularization(Ridge(reg_lambda))

        else:
            self.model.add_regularization(Empty())

        layers = model_dict['layers']
        for layer in layers:
            n_neurons = layer['n_neurons']
            activation = layer['activation']
            initializer = layer['initializer']

            match activation:
                case "sigmoid":
                    activation = Sigmoid()
                case "relu":
                    activation = ReLU()
                case "leaky_relu":
                    activation = LeakyReLu()
                case "softplus":
                    activation = Softplus()
                case "tanh":
                    activation = Tanh()

            match initializer:
                case "xavier":
                    initializer = Xavier()
                case "he":
                    initializer = He()

            self.model.add_layer(n_neurons, activation, initializer)

        loss_function = self._load_loss_function(n_classes)

        self._update_model_dict(model_dict, loss_function, n_classes)

        return self.model