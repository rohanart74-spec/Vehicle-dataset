# Vehicle-dataset
Day 1-4 AI/ML project(Regression)

pip install pandas numpy matplotlib seaborn scikit-learn

# 1
import pandas as pd

# Load CSV file from your computer
df = pd.read_csv(r"D:\car\archive (2)\car data.csv")

# Display first 5 records
print(df.head())

# Dataset information
print(df.info())


# 2

import kagglehub
from kagglehub import KaggleDatasetAdapter

df = kagglehub.dataset_load(
    KaggleDatasetAdapter.PANDAS,
    "nehalbirla/vehicle-dataset-from-cardekho",
    "car data.csv"
)

print(df.head())


# 3
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(10, 6))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Car Dataset Correlation Heatmap")
plt.show()
