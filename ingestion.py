import os
import pandas as pd

BASE_DIR = os.path.dirname(__file__)

file_path = os.path.join(BASE_DIR, "data", "houses.csv")

print("Reading from:", file_path)

df = pd.read_csv(file_path)

print("✅ Data loaded successfully")
print("Shape:", df.shape)