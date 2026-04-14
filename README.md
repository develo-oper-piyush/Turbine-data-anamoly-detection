# Turbine Anomaly Detection

An unsupervised machine learning system for detecting anomalous patterns in turbine sensor data using the Isolation Forest algorithm. This project identifies unusual sensor readings that may indicate engine degradation, faulty sensors, or abnormal operating conditions.

## Overview

This project applies anomaly detection to the NASA C-MAPSS (Turbofan Engine Degradation Simulation) dataset. Using Isolation Forest, the system identifies sensor readings that deviate from normal engine behavior patterns without requiring labeled failure data.

## Dataset

The project uses the **NASA Turbofan Engine Degradation Dataset (C-MAPSS)**, specifically the FD001 training set:

- **Engine Units**: Multiple turbofan engines
- **Cycles**: Operating steps or time periods
- **Operating Settings**: `setting_1`, `setting_2`, `setting_3`
- **Sensors**: 21 sensor measurements per cycle

## Features

- Data preprocessing with missing value handling
- MinMax normalization (0-1 scaling)
- Isolation Forest anomaly detection
- Sensor visualization and analysis
- Interactive Streamlit dashboard for real-time analysis

## Project Structure

```
├── turbine_anomaly_detection.py    # Standalone Python script
├── turbine_anomaly_detection.ipynb # Jupyter notebook version
├── app.py                          # Streamlit dashboard
├── train_FD001.txt                 # Dataset file
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

## Installation

1. Clone the repository:

```bash
git clone <repository-url>
cd turbine-anomaly-detection
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Option 1: Run the Python Script

```bash
python turbine_anomaly_detection.py
```

### Option 2: Run the Jupyter Notebook

```bash
jupyter notebook turbine_anomaly_detection.ipynb
```

### Option 3: Run the Streamlit Dashboard

```bash
streamlit run app.py
```

## Methodology

### Data Preprocessing

- Removes fully empty columns
- Handles missing values with median imputation
- Applies MinMax scaling to normalize sensor values to [0, 1] range

### Anomaly Detection

The system uses Isolation Forest with the following parameters:

- **Algorithm**: Isolation Forest
- **Contamination Rate**: 5%
- **Random State**: 42 (for reproducibility)

### Output Classification

The model classifies sensor readings as:

- **Normal (1)**: Standard engine behavior
- **Anomaly (-1)**: Unusual readings indicating potential issues

## Dependencies

- pandas >= 2.0.0
- numpy >= 1.24.0
- scikit-learn >= 1.3.0
- matplotlib >= 3.7.0
- plotly >= 5.17.0
- streamlit >= 1.28.0

See `requirements.txt` for installation details.

## License

MIT License

## References

- Saxena, A., Goebel, K. (2008). "Turbofan Engine Degradation Simulation Data Set". NASA Ames Research Center.
- Liu, F. T., Ting, K. M., Zhou, Z. H. (2008). "Isolation Forest". IEEE Transactions on Knowledge and Data Engineering.

Machine learning models work better when the data is clean and on a similar scale.

This project does two important preprocessing steps:

- Removes fully empty columns if they exist
- Normalizes the data using `MinMaxScaler`

### Why MinMaxScaler?

The sensor values are on different scales.
For example, one sensor may have values around 640, while another may have values around 8 or 0.03.
`MinMaxScaler` converts all values into the range 0 to 1 so that no single feature dominates the model.

## Explanation of the Plots

### 1. Sensor vs Cycle Plot

This plot shows how one sensor changes over time for a single engine unit.

What it means:

- X-axis: cycle number
- Y-axis: sensor reading
- Each point: one reading at a specific cycle

How to explain it to someone else:

> “This graph shows how a turbine sensor behaves as the engine keeps running. If the line changes gradually or starts drifting, that can be a sign that the turbine is aging or behaving abnormally.”

### 2. Anomaly Detection Plot

This plot shows the same sensor readings, but now the model highlights unusual points.

What it means:

- Blue points: normal readings
- Red points: anomaly readings
- The red points are the ones the model thinks are unusual compared with the rest of the data

How to explain it to someone else:

> “The blue dots are normal sensor readings, and the red dots are readings that do not fit the regular pattern. These unusual points may indicate early signs of turbine problems.”

## What Isolation Forest Does

Isolation Forest is an anomaly detection algorithm.

It works by trying to isolate each data point.
Points that are very different from the rest get isolated more quickly, so the model marks them as anomalies.

### Simple Explanation

You can explain Isolation Forest like this:

> “The model looks for readings that stand out from the rest. If a reading is hard to separate from normal data, it is treated as normal. If it is easy to separate because it is unusual, it is flagged as an anomaly.”

### Why We Used Isolation Forest Here

We used Isolation Forest because:

- The task is anomaly detection, not classification
- We do not have labeled failure classes for every reading
- It works well for rare abnormal patterns
- It is simple and beginner-friendly
- It is a good choice for sensor data

### Why Not Use Something Else?

We did not use more advanced methods because this project is meant to stay simple and understandable.

Some alternatives and why they were not chosen:

- Logistic Regression: needs labels and is better for classification
- SVM: also usually used for classification or supervised tasks
- LSTM or deep learning: more complex and not necessary for a beginner-level anomaly detection project
- K-Means: useful for clustering, but not designed specifically for anomaly detection

## Questions and Answers

### 1. What is this project trying to do?

It tries to find unusual turbine sensor readings that may indicate abnormal behavior or degradation.

### 2. Why is this called anomaly detection?

Because the model is looking for values that do not match the normal pattern.
Those unusual values are called anomalies.

### 3. What does the dataset represent?

It contains sensor readings from turbofan engines across multiple operating cycles.
Each row is one observation from one engine at one cycle.

### 4. Why do we use the `cycle` column?

The cycle column shows how many operating steps the engine has completed.
It helps us see how sensor values change over time.

### 5. Why do we remove `unit` and `cycle` from the features?

`unit` is just an engine identifier, and `cycle` is mainly used for time-based plotting.
They are not direct sensor features for the anomaly model.

### 6. Why do we manually add column names?

The raw C-MAPSS text file does not contain headers.
So we assign the correct names ourselves.

### 7. Why do we use `header=None` when loading the file?

Because the file has no header row.
If we do not set `header=None`, pandas may treat the first row as column names incorrectly.

### 8. Why do we use `sep=r"\s+"` when reading the file?

The dataset values are separated by spaces.
This tells pandas to split the file correctly using whitespace.

### 9. Why do we normalize the data?

Normalization brings all sensor values into a similar range.
This makes the model more stable and prevents large-valued columns from dominating the results.

### 10. Why is `contamination=0.05` used?

It tells the model to expect about 5% of the data to be anomalies.
This is a simple assumption for testing abnormal patterns.

### 11. What does `1` and `-1` mean in the anomaly column?

- `1` means normal
- `-1` means anomaly

### 12. Are all red points actual failures?

Not always.
The model only says these points are unusual.
They should be treated as suspicious readings, not automatic proof of failure.

### 13. What does the first plot tell us?

It shows the trend of one sensor over time.
This helps us see whether the engine behavior is stable or drifting.

### 14. What does the second plot tell us?

It shows where the model found unusual readings on that sensor trend.
The red points are the outliers.

### 15. How can I explain the overall project in one or two lines?

> “This project uses turbine sensor data and a machine learning model to find unusual readings. The model highlights suspicious sensor values that may indicate abnormal engine behavior.”

### 16. How can I explain Isolation Forest in simple words?

> “Isolation Forest finds data points that stand out from the rest. If a reading is unusual, it gets flagged as an anomaly.”

### 17. How can I explain the plots to someone?

> “The first plot shows how a sensor changes over time. The second plot shows which of those sensor values the model thinks are abnormal.”

## Beginner-Friendly Summary

If you need a very short explanation for presentation or viva, you can say:

> “I used the NASA C-MAPSS turbine dataset to detect abnormal sensor patterns. First I cleaned and scaled the data. Then I plotted sensor behavior over time and used Isolation Forest to find unusual readings. The red points in the graph are the anomalies detected by the model.”

## How to Run the Project

1. Put `train_FD001.txt` in the same folder as the script or notebook.
2. Run `turbine_anomaly_detection.py` or open `turbine_anomaly_detection.ipynb`.
3. The program will print the anomaly count, show the first few rows, and display the plots.

## Notes

- This is a simple machine learning project, not a deep learning project.
- The goal is to detect unusual behavior, not to predict exact engine failure time.
- The red anomaly points are useful indicators for further investigation.
