# IQR and Handling Outliers in Iris Dataset

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------------------
# Step 1: Load Dataset
# ----------------------------------------

dataset = pd.read_csv("Iris.csv")

print("========== FIRST 5 RECORDS ==========")
print(dataset.head())

print("\n========== DATASET INFORMATION ==========")
print(dataset.info())

# ----------------------------------------
# Step 2: Check Missing Values
# ----------------------------------------

print("\n========== MISSING VALUES ==========")
print(dataset.isnull().sum())

# Fill missing numeric values if present
numeric_columns = dataset.select_dtypes(include=np.number).columns
dataset[numeric_columns] = dataset[numeric_columns].fillna(
    dataset[numeric_columns].mean()
)

# ----------------------------------------
# Step 3: Remove Duplicate Records
# ----------------------------------------

print("\nDuplicate Records :", dataset.duplicated().sum())

dataset.drop_duplicates(inplace=True)

# ----------------------------------------
# Step 4: Remove ID Column
# ----------------------------------------

if "Id" in dataset.columns:
    dataset.drop("Id", axis=1, inplace=True)

print("\nDataset Shape Before Removing Outliers :", dataset.shape)

# Numerical Features
features = dataset.select_dtypes(include=np.number).columns

# Store Original Statistics
original_mean = dataset[features].mean()
original_median = dataset[features].median()
original_std = dataset[features].std()

# ----------------------------------------
# Step 5: IQR Analysis
# ----------------------------------------

cleaned_dataset = dataset.copy()

print("\n========== IQR ANALYSIS ==========")

for feature in features:

    Q1 = cleaned_dataset[feature].quantile(0.25)
    Q3 = cleaned_dataset[feature].quantile(0.75)

    IQR = Q3 - Q1

    lower_fence = Q1 - 1.5 * IQR
    upper_fence = Q3 + 1.5 * IQR

    outliers = cleaned_dataset[
        (cleaned_dataset[feature] < lower_fence) |
        (cleaned_dataset[feature] > upper_fence)
    ]

    print("\nFeature :", feature)
    print("Q1 :", Q1)
    print("Q3 :", Q3)
    print("IQR :", IQR)
    print("Lower Fence :", lower_fence)
    print("Upper Fence :", upper_fence)
    print("Number of Outliers :", len(outliers))

    # Remove Outliers
    cleaned_dataset = cleaned_dataset[
        (cleaned_dataset[feature] >= lower_fence) &
        (cleaned_dataset[feature] <= upper_fence)
    ]

# ----------------------------------------
# Step 6: Statistics After Cleaning
# ----------------------------------------

new_mean = cleaned_dataset[features].mean()
new_median = cleaned_dataset[features].median()
new_std = cleaned_dataset[features].std()

# ----------------------------------------
# Step 7: Mean Comparison
# ----------------------------------------

print("\n========== MEAN COMPARISON ==========")

mean_table = pd.DataFrame({
    "Before": original_mean,
    "After": new_mean
})

print(mean_table)

# ----------------------------------------
# Step 8: Median Comparison
# ----------------------------------------

print("\n========== MEDIAN COMPARISON ==========")

median_table = pd.DataFrame({
    "Before": original_median,
    "After": new_median
})

print(median_table)

# ----------------------------------------
# Step 9: Standard Deviation Comparison
# ----------------------------------------

print("\n========== STANDARD DEVIATION COMPARISON ==========")

std_table = pd.DataFrame({
    "Before": original_std,
    "After": new_std
})

print(std_table)

# ----------------------------------------
# Step 10: Dataset Shape Comparison
# ----------------------------------------

print("\n========== DATASET SHAPE ==========")

print("Before :", dataset.shape)
print("After  :", cleaned_dataset.shape)

# ----------------------------------------
# Step 11: Boxplots
# ----------------------------------------

plt.figure(figsize=(10,6))
dataset.boxplot()
plt.title("Before Removing Outliers")
plt.grid(True)
plt.show()

plt.figure(figsize=(10,6))
cleaned_dataset.boxplot()
plt.title("After Removing Outliers")
plt.grid(True)
plt.show()

# ----------------------------------------
# Step 12: Interpretation
# ----------------------------------------

print("\n========== INTERPRETATION ==========")

print("""
1. Q1 and Q3 define the middle 50% of the data.

2. IQR = Q3 - Q1.

3. Values below the Lower Fence or above the Upper Fence
   are considered outliers.

4. Removing outliers reduces extreme values and improves
   dataset consistency.

5. Mean usually changes more than the median because the
   mean is affected by extreme values.

6. Median generally remains similar because it is resistant
   to outliers.

7. Standard deviation decreases after removing outliers,
   showing lower variability.

8. The number of rows decreases after removing outliers,
   while the number of columns remains unchanged.

9. A cleaned dataset generally provides better performance
   for statistical analysis and machine learning models.
""")