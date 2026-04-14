# STREAMLIT DASHBOARD
# DATASET - C-MAPSS from NASA

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler

# --- Page Configuration ---
st.set_page_config(page_title="Turbine Anomaly Detection", page_icon="⚙️", layout="wide")
st.title("⚙️ Turbine Anomaly Detection Dashboard (Unsupervised)")
st.markdown("Interactive pipeline for detecting anomalous sensor readings using Isolation Forest.")

# --- Sidebar: File Upload ---
st.sidebar.header("1. Data Input")
uploaded_file = st.sidebar.file_uploader("Upload Turbine Data (.txt)", type=["txt", "csv"])

if uploaded_file is not None:
    @st.cache_data
    def load_data(file):
        # Step 2 from your .ipynb: Load dataset
        data = pd.read_csv(file, header=None, sep=r"\s+", engine="python")
        data = data.dropna(axis=1, how="all")
        
        column_names = ["unit", "cycle", "setting_1", "setting_2", "setting_3"]
        for i in range(1, 22):
            column_names.append(f"sensor_{i}")
            
        data = data.iloc[:, :len(column_names)]
        data.columns = column_names
        return data

    with st.spinner("Loading dataset..."):
        dataset = load_data(uploaded_file)
        
    feature_columns = [col for col in dataset.columns if col not in ["unit", "cycle"]]

    # --- Dashboard Layout: Tabs ---
    tabs = st.tabs([
        "📊 Exploratory Data Analysis", 
        "🛠️ Data Engineering & Cleaning", 
        "🧠 Model Training", 
        "📈 Performance & Visualization"
    ])

    # ==========================================
    # TAB 1: EDA & HEATMAP
    # ==========================================
    with tabs[0]:
        st.header("Exploratory Data Analysis (EDA)")
        
        st.subheader("Correlation Heatmap")
        st.markdown("Visualizing the relationships between different sensors and operational settings.")
        # Compute correlation matrix
        corr_matrix = dataset[feature_columns].corr()
        fig_corr = px.imshow(corr_matrix, text_auto=False, aspect="auto", color_continuous_scale='RdBu_r')
        fig_corr.update_layout(height=600)
        st.plotly_chart(fig_corr, use_container_width=True)

        st.divider()

        st.subheader("Sensor Lifecycle Visualization")
        col_eda1, col_eda2 = st.columns(2)
        with col_eda1:
            sel_unit = st.selectbox("Select Engine Unit:", dataset["unit"].unique(), key="eda_unit")
        with col_eda2:
            sel_sensor = st.selectbox("Select Sensor:", feature_columns, index=feature_columns.index("sensor_2"), key="eda_sensor")
            
        engine_data_eda = dataset[dataset["unit"] == sel_unit]
        fig_eda = px.line(engine_data_eda, x="cycle", y=sel_sensor, 
                          title=f"{sel_sensor.capitalize()} vs Cycle for Engine Unit {sel_unit}",
                          markers=True)
        fig_eda.update_traces(line_color="blue", marker=dict(size=4))
        st.plotly_chart(fig_eda, use_container_width=True)

    # ==========================================
    # TAB 2: DATA ENGINEERING & CLEANING
    # ==========================================
    with tabs[1]:
        st.header("Data Engineering & Cleaning")
        
        # 1. Handle Invalid Zeros
        st.subheader("1. Handle Invalid Zeros")
        st.markdown("In many datasets, a value of exactly `0` might indicate a broken sensor rather than a true reading.")
        zero_cols = st.multiselect("Select columns where '0' is impossible/invalid:", feature_columns)
        
        if st.button("Replace Zeros with Median"):
            for col in zero_cols:
                # Replace 0 with NaN, then impute with median
                median_val = dataset[dataset[col] != 0][col].median()
                dataset[col] = dataset[col].replace(0, median_val)
            st.success(f"Successfully replaced zeros in {len(zero_cols)} columns with their respective medians.")

        st.divider()

        # 2. IQR Outlier Removal
        st.subheader("2. Outlier Removal (IQR Method)")
        st.markdown("Remove extreme statistical outliers before training the model to establish a cleaner 'normal' baseline.")
        iqr_cols = st.multiselect("Select columns for IQR filtering:", feature_columns, default=["sensor_2", "sensor_3", "sensor_4"])
        iqr_multiplier = st.slider("IQR Multiplier (Standard is 1.5):", 1.0, 3.0, 1.5, 0.1)
        
        if st.button("Apply IQR Filter"):
            initial_rows = len(dataset)
            for col in iqr_cols:
                Q1 = dataset[col].quantile(0.25)
                Q3 = dataset[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - iqr_multiplier * IQR
                upper_bound = Q3 + iqr_multiplier * IQR
                dataset = dataset[(dataset[col] >= lower_bound) & (dataset[col] <= upper_bound)]
            
            rows_removed = initial_rows - len(dataset)
            st.success(f"Removed {rows_removed} statistical outliers using the IQR method. Remaining data points: {len(dataset)}")
            
        # Standard .ipynb preprocessing (Inf to NaN, fillna, MinMax Scale)
        st.session_state['cleaned_data'] = dataset.replace([np.inf, -np.inf], np.nan).copy()
        for col in feature_columns:
            st.session_state['cleaned_data'][col] = st.session_state['cleaned_data'][col].fillna(st.session_state['cleaned_data'][col].median())
        
        scaler = MinMaxScaler()
        scaled_features = scaler.fit_transform(st.session_state['cleaned_data'][feature_columns])
        st.session_state['scaled_data'] = pd.DataFrame(scaled_features, columns=feature_columns)
        st.info("✅ Infinite values handled, missing values median-imputed, and MinMax scaling applied.")

    # ==========================================
    # TAB 3: MODEL TRAINING
    # ==========================================
    with tabs[2]:
        st.header("Model Training (Isolation Forest)")
        st.markdown("Train the unsupervised anomaly detection model on the cleaned and scaled dataset.")
        
        if 'scaled_data' in st.session_state:
            contamination_rate = st.slider("Contamination Rate (Expected % of anomalies):", 0.01, 0.20, 0.05, 0.01)
            
            if st.button("🚀 Train Isolation Forest"):
                with st.spinner("Training model and predicting anomalies..."):
                    # Build and train the model from your .ipynb
                    model = IsolationForest(contamination=contamination_rate, random_state=42)
                    st.session_state['model'] = model.fit(st.session_state['scaled_data'])
                    
                    # Predict (-1 is anomaly, 1 is normal)
                    predictions = model.predict(st.session_state['scaled_data'])
                    st.session_state['cleaned_data']["anomaly"] = predictions
                    
                    # Get raw anomaly scores
                    scores = model.decision_function(st.session_state['scaled_data'])
                    st.session_state['cleaned_data']["anomaly_score"] = scores
                    
                st.success("Model trained successfully! Navigate to the Performance tab to view the results.")
        else:
            st.warning("Please complete the Data Engineering step first.")

    # ==========================================
    # TAB 4: PERFORMANCE & VISUALIZATION
    # ==========================================
    with tabs[3]:
        st.header("Performance Evaluation & Visualization")
        
        if 'anomaly' in st.session_state.get('cleaned_data', pd.DataFrame()).columns:
            df_results = st.session_state['cleaned_data']
            
            anomaly_count = int((df_results["anomaly"] == -1).sum())
            normal_count = int((df_results["anomaly"] == 1).sum())
            
            # --- SUPERVISED METRICS EXPLANATION (EXHIBITION PREP) ---
            st.error("### ⚠️ Note on Supervised Metrics (Accuracy, Precision, Recall, F1)")
            st.markdown("""
            This application uses an **Unsupervised Learning** technique (Isolation Forest). Because the C-MAPSS dataset does not contain an explicit 'Target Label' indicating exactly which cycle an anomaly occurred, we **cannot** mathematically calculate standard supervised metrics like Accuracy, Precision, Recall, or F1-Score. 
            
            *In a real-world enterprise setting, you would evaluate this unsupervised model by cross-referencing the detected anomalies below against real maintenance logs.*
            """)
            
            st.divider()

            # --- UNSUPERVISED PERFORMANCE METRICS ---
            st.subheader("Unsupervised Performance Metrics")
            col_res1, col_res2, col_res3 = st.columns(3)
            col_res1.metric("Total Data Points Evaluated", len(df_results))
            col_res2.metric("Normal Points (Inliers)", normal_count)
            col_res3.metric("Anomalies Detected (Outliers)", anomaly_count, delta_color="inverse")
            
            # Anomaly Score Distribution
            st.subheader("Anomaly Score Distribution")
            st.markdown("Lower (negative) scores indicate a higher likelihood of being an anomaly.")
            fig_dist = px.histogram(df_results, x="anomaly_score", color=df_results["anomaly"].astype(str),
                                    color_discrete_map={"1": "blue", "-1": "red"},
                                    title="Distribution of Isolation Forest Decision Scores",
                                    labels={"anomaly_score": "Decision Function Score", "color": "Prediction"})
            st.plotly_chart(fig_dist, use_container_width=True)

            st.divider()

            # --- VISUALIZATION (From .ipynb) ---
            st.subheader("Anomaly Detection Visualization")
            col_viz1, col_viz2 = st.columns(2)
            with col_viz1:
                selected_unit_viz = st.selectbox("Select Engine Unit to View:", df_results["unit"].unique(), key="viz_unit")
            with col_viz2:
                selected_sensor_viz = st.selectbox("Select Sensor to View:", feature_columns, index=feature_columns.index("sensor_2"), key="viz_sensor")

            engine_data_viz = df_results[df_results["unit"] == selected_unit_viz]
            
            fig_anom = go.Figure()
            # Normal points
            normal_pts = engine_data_viz[engine_data_viz["anomaly"] == 1]
            fig_anom.add_trace(go.Scatter(x=normal_pts["cycle"], y=normal_pts[selected_sensor_viz],
                mode='markers', name='Normal', marker=dict(color='blue', size=5, opacity=0.6)))
            # Anomaly points
            anomaly_pts = engine_data_viz[engine_data_viz["anomaly"] == -1]
            fig_anom.add_trace(go.Scatter(x=anomaly_pts["cycle"], y=anomaly_pts[selected_sensor_viz],
                mode='markers', name='Anomaly', marker=dict(color='red', size=8, symbol='x')))

            fig_anom.update_layout(title=f"Detected Anomalies on {selected_sensor_viz.capitalize()} (Engine {selected_unit_viz})",
                                   xaxis_title="Cycle", yaxis_title=selected_sensor_viz.capitalize())
            st.plotly_chart(fig_anom, use_container_width=True)

        else:
            st.warning("Please train the model in the 'Model Training' tab first.")

else:
    st.info("👆 Please upload the `train_FD001.txt` dataset from the sidebar to begin.")