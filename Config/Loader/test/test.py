from Config.Loader.ConfigLoader import ConfigLoader
from Config.Validator.ConfigValidator import ConfigValidator

path = "../../../config.json"

validator = ConfigValidator()

validated_config = validator.validate_config(path)

if validated_config is None:
    print("Config validation failed")
    exit(0)

loader = ConfigLoader()

model, stream, raport = loader.load_config(validated_config)

monitor = raport[0]
loss_chart = raport[1]