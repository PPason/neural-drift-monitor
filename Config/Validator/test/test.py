from Config.Validator.ConfigValidator import ConfigValidator

path = "../../../config.json"

validator = ConfigValidator()

print(validator.validate_config(path))