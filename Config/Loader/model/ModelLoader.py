from nn.MLP import MLP
from nn.activation.Linear import Linear
from nn.activation.Sigmoid import Sigmoid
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

    def load_loss_function(self, n_classes):
        if n_classes == 2:
            self.model.add_layer(1, Sigmoid(), Xavier())
            self.model.add_loss_function(BinaryCrossEntropy())
        else:
            self.model.add_layer(n_classes, Linear(), Xavier())
            self.model.add_loss_function(SoftmaxCrossEntropy())

        return self.model

    def load_model(self, model_dict, n_classes):
        batch_size = model_dict['batch_size']
        random_state = model_dict['random_state']

        self.model = MLP(batch_size=batch_size, random_state=random_state)

        optimizer = model_dict["optimizer"]

        match optimizer:
            case 'adam':
                self.model.add_optimizer(Adam(learning_rate=optimizer["learning_rate"],
                                              momentum_coefficient_1=optimizer['beta1'],
                                              momentum_coefficient_2=optimizer['beta2'],
                                              clip_threshold=optimizer['clip_threshold']))
            case 'adamw':
                self.model.add_optimizer(AdamW(learning_rate=optimizer['learning_rate'],
                                               momentum_coefficient_1=optimizer['beta1'],
                                               momentum_coefficient_2=optimizer['beta2'],
                                               clip_threshold=optimizer['clip_threshold'],
                                               weight_decay=optimizer['wd']))
            case 'gd':
                self.model.add_optimizer(GradientDescent(learning_rate=optimizer['learning_rate'],
                                                         clip_threshold=optimizer['clip_threshold']))
            case 'gdm':
                self.model.add_optimizer(GradientDescentMomentum(learning_rate=optimizer['learning_rate'],
                                                                 momentum_coefficient=optimizer['beta1'],
                                                                 clip_threshold=optimizer['clip_threshold']))
            case 'rmsprop':
                self.model.add_optimizer(RMSprop(learning_rate=optimizer['learning_rate'],
                                                 clip_threshold=optimizer['clip_threshold'],
                                                 gamma=optimizer['beta1']))
            case 'adagrad':
                self.model.add_optimizer(AdaGrad(learning_rate=optimizer['learning_rate'],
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

            self.model.add_layer(n_neurons, activation, initializer)

        self.model = self.load_loss_function(n_classes)

        return self.model