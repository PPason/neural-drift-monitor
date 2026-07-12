import os
from pathlib import Path
import datetime

x = datetime.datetime.now()
directory = x.strftime("%d-%m-%Y %H-%M-%S")

PROJECT_ROOT = Path(__file__).resolve().parent

try:
    os.mkdir(f"{PROJECT_ROOT}/saved/{directory}")
except FileExistsError:
    print(f"Directory '{directory}' already exists.")
except PermissionError:
    print(f"Permission denied: Unable to create '{directory}'.")
except Exception as e:
    print(f"An error occurred: {e}")

SAVING_DIR = PROJECT_ROOT / f"saved/{directory}"