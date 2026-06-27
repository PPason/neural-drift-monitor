from ConfigLoader.ConfigLoader import ConfigLoader

path = "../../config.json"

loader = ConfigLoader()

model = loader.load_config(path)

print(model)