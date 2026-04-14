import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler


# Step 1: Import libraries

print(" Turbine Anomaly Detection ")


# Step 2: Load dataset

# Set the dataset file name.
file = "train_FD001.txt"

# Read the file with no header because the dataset does not contain column names.
data = pd.read_csv(file, header=None, sep=r"\s+", engine="python")

# Remove fully empty columns that may appear because of trailing spaces.
data = data.dropna(axis=1, how="all")

# Create the expected column names for the C-MAPSS dataset.
column_names = ["unit", "cycle", "setting_1", "setting_2", "setting_3"]

# Add sensor column names from sensor_1 to sensor_21.
for sensor_number in range(1, 22):
    column_names.append(f"sensor_{sensor_number}")

# Keep only the required number of columns and assign the manual column names.
data = data.iloc[:, :len(column_names)]
data.columns = column_names


# Step 3: Data preprocessing

# Replace any infinite values with missing values, then make a copy for processing.
dataset = data.replace([np.inf, -np.inf], np.nan).copy()

# Select columns for model training.
# The unit and cycle columns are kept for reference, but they are not used as model features.
feature_columns = [column_name for column_name in dataset.columns if column_name not in ["unit", "cycle"]]

# Fill any missing values with the column median to keep the script simple and robust.
for column_name in feature_columns:
    dataset[column_name] = dataset[column_name].fillna(dataset[column_name].median())

# Scale the feature columns to the range [0, 1] using MinMaxScaler.
scaler = MinMaxScaler()
scaled_features = scaler.fit_transform(dataset[feature_columns])

# Convert the scaled data back to a DataFrame for easier handling.
scaled_feature_data = pd.DataFrame(scaled_features, columns=feature_columns)


# Step 4: Exploratory Data Analysis (EDA)

# Use a simple matplotlib grid for the plot.
plt.grid(True, linestyle="--", alpha=0.4)

# Plot one sensor against time (cycle) for a single engine unit.
engine_unit = dataset["unit"].iloc[0]
engine_data = dataset[dataset["unit"] == engine_unit].copy()

plt.figure(figsize=(10, 5))
plt.plot(engine_data["cycle"], engine_data["sensor_2"], marker="o", linewidth=1, color="blue")
plt.title(f"Sensor 2 vs Cycle for Engine Unit {engine_unit}")
plt.xlabel("Cycle")
plt.ylabel("Sensor 2")
plt.tight_layout()


# Step 5: Model building

# Create the Isolation Forest model for anomaly detection.
model = IsolationForest(contamination=0.05, random_state=42)

# Train the model on the scaled sensor data.
model.fit(scaled_feature_data)


# Step 6: Prediction

# Predict normal points and anomalies.
predictions = model.predict(scaled_feature_data)

# Add the anomaly results to the dataset.
# 1 means normal, and -1 means anomaly.
dataset["anomaly"] = predictions


# Step 7: Visualization

# Create a new plot that highlights anomaly points in red.
plt.figure(figsize=(10, 5))

# Plot the normal points.
normal_points = engine_data[dataset.loc[engine_data.index, "anomaly"] == 1]
plt.scatter(normal_points["cycle"], normal_points["sensor_2"], color="blue", label="Normal", s=40)

# Plot the anomaly points.
anomaly_points = engine_data[dataset.loc[engine_data.index, "anomaly"] == -1]
plt.scatter(anomaly_points["cycle"], anomaly_points["sensor_2"], color="red", label="Anomaly", s=50)

plt.title(f"Anomaly Detection on Sensor 2 for Engine Unit {engine_unit}")
plt.xlabel("Cycle")
plt.ylabel("Sensor 2")
plt.legend()
plt.tight_layout()


# Step 8: Output

# Count how many anomalies were detected in the whole dataset.
anomaly_count = int((dataset["anomaly"] == -1).sum())

# Print the number of anomalies.
print(f"\nNumber of anomalies detected: {anomaly_count}")

# Show the first few rows of the dataset with the anomaly column.
print("\nFirst few rows of the dataset:")
print(dataset.head())

# Display the plots.
plt.show()