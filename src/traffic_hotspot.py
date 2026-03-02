# traffic_hotspot.py
# Spatio-Temporal Mining of Urban Traffic Congestion Hotspots
# Using ST-DBSCAN and LSTM Forecasting
# Dataset: METR-LA (Los Angeles loop detector data)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.cluster import DBSCAN
from scipy.spatial.distance import cdist
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# SECTION 1: SIMULATE METR-LA STYLE DATASET
# (If you have the actual .h5 file, replace this block)
# ─────────────────────────────────────────────

np.random.seed(42)

NUM_SENSORS = 50
TIME_STEPS = 2016  # ~1 week at 5-min intervals

# Simulate sensor GPS coordinates (LA area bounding box)
sensor_lats = np.random.uniform(33.85, 34.10, NUM_SENSORS)
sensor_lons = np.random.uniform(-118.45, -118.15, NUM_SENSORS)

# Simulate traffic speed data (mph) with daily patterns + noise
time_index = pd.date_range(start='2012-03-01', periods=TIME_STEPS, freq='5min')

def generate_speed(n_steps):
    hour = np.array([t.hour for t in pd.date_range(start='2012-03-01', periods=n_steps, freq='5min')])
    base_speed = 60 - 30 * np.exp(-((hour - 8)**2) / 4) - 25 * np.exp(-((hour - 17)**2) / 3)
    noise = np.random.normal(0, 4, n_steps)
    return np.clip(base_speed + noise, 5, 75)

speed_data = np.stack([generate_speed(TIME_STEPS) for _ in range(NUM_SENSORS)], axis=1)
df_speed = pd.DataFrame(speed_data, index=time_index, columns=[f'sensor_{i}' for i in range(NUM_SENSORS)])

print(f"Dataset shape: {df_speed.shape}")
print(df_speed.head())

# ─────────────────────────────────────────────
# SECTION 2: ST-DBSCAN HOTSPOT DETECTION
# ─────────────────────────────────────────────

CONGESTION_THRESHOLD = 25  # mph — below this = congested
SPATIAL_EPS = 0.05          # ~5km in lat/lon degrees
TEMPORAL_EPS = 3            # number of 5-min intervals
MIN_SAMPLES = 3

def run_st_dbscan(df_speed, sensor_lats, sensor_lons, time_window_start, window_size=12):
    """Detect congestion clusters in a given time window."""
    window = df_speed.iloc[time_window_start:time_window_start + window_size]
    mean_speed = window.mean(axis=0).values

    congested_mask = mean_speed < CONGESTION_THRESHOLD
    congested_indices = np.where(congested_mask)[0]

    if len(congested_indices) < MIN_SAMPLES:
        return [], []

    coords = np.column_stack([
        sensor_lats[congested_indices],
        sensor_lons[congested_indices]
    ])

    db = DBSCAN(eps=SPATIAL_EPS, min_samples=MIN_SAMPLES).fit(coords)
    labels = db.labels_

    clusters = []
    for label in set(labels):
        if label == -1:
            continue
        cluster_sensors = congested_indices[labels == label]
        cluster_speeds = mean_speed[cluster_sensors]
        clusters.append({
            'label': label,
            'sensor_ids': cluster_sensors,
            'centroid_lat': sensor_lats[cluster_sensors].mean(),
            'centroid_lon': sensor_lons[cluster_sensors].mean(),
            'mean_speed': cluster_speeds.mean(),
            'size': len(cluster_sensors)
        })

    return clusters, congested_indices

# Run on a peak-hour window (morning rush ~8AM)
PEAK_WINDOW = 96  # 8 hours in from start = 8AM
clusters, congested_idx = run_st_dbscan(df_speed, sensor_lats, sensor_lons, PEAK_WINDOW)

print(f"\nDetected {len(clusters)} congestion clusters during peak hour window")
for c in clusters:
    print(f"  Cluster {c['label']}: {c['size']} sensors, mean speed = {c['mean_speed']:.1f} mph, center=({c['centroid_lat']:.4f}, {c['centroid_lon']:.4f})")

# ─────────────────────────────────────────────
# SECTION 3: VISUALIZE HOTSPOT MAP
# ─────────────────────────────────────────────

plt.figure(figsize=(10, 7))
plt.scatter(sensor_lons, sensor_lats, c='green', s=40, label='Normal Flow', zorder=2)

if len(congested_idx) > 0:
    plt.scatter(sensor_lons[congested_idx], sensor_lats[congested_idx],
                c='red', s=80, label='Congested Sensors', zorder=3)

for c in clusters:
    plt.annotate(f"C{c['label']}", (c['centroid_lon'], c['centroid_lat']),
                 fontsize=9, color='darkred', fontweight='bold')

plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.title('ST-DBSCAN: Detected Congestion Hotspots (Morning Peak Hour)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/cluster_plot.png', dpi=150)
plt.show()
print("Cluster plot saved to results/cluster_plot.png")

# ─────────────────────────────────────────────
# SECTION 4: PREPARE TIME-SERIES FOR LSTM
# ─────────────────────────────────────────────

# Use average speed across all sensors as the forecasting signal
avg_speed = df_speed.mean(axis=1).values.reshape(-1, 1)

scaler = MinMaxScaler()
avg_speed_scaled = scaler.fit_transform(avg_speed)

SEQ_LEN = 12   # 1 hour of history (12 x 5min)
HORIZON = 3    # predict 15 minutes ahead

def create_sequences(data, seq_len, horizon):
    X, y = [], []
    for i in range(len(data) - seq_len - horizon):
        X.append(data[i:i+seq_len])
        y.append(data[i+seq_len:i+seq_len+horizon])
    return np.array(X), np.array(y)

X, y = create_sequences(avg_speed_scaled, SEQ_LEN, HORIZON)

split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

print(f"\nTraining samples: {X_train.shape}, Test samples: {X_test.shape}")

# ─────────────────────────────────────────────
# SECTION 5: LSTM MODEL
# ─────────────────────────────────────────────

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(SEQ_LEN, 1)),
    Dropout(0.2),
    LSTM(32),
    Dropout(0.2),
    Dense(HORIZON)
])

model.compile(optimizer='adam', loss='mse')
model.summary()

early_stop = EarlyStopping(patience=5, restore_best_weights=True)

history = model.fit(
    X_train, y_train.reshape(y_train.shape[0], -1),
    epochs=30,
    batch_size=32,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=1
)

# ─────────────────────────────────────────────
# SECTION 6: EVALUATE AND VISUALIZE RESULTS
# ─────────────────────────────────────────────

y_pred_scaled = model.predict(X_test)

# Inverse transform (only first horizon step for evaluation)
y_pred = scaler.inverse_transform(y_pred_scaled[:, 0].reshape(-1, 1)).flatten()
y_true = scaler.inverse_transform(y_test[:, 0].reshape(-1, 1)).flatten()

mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-5))) * 100

print(f"\n── Forecasting Results ──")
print(f"MAE  : {mae:.4f} mph")
print(f"RMSE : {rmse:.4f} mph")
print(f"MAPE : {mape:.2f}%")

# Plot predictions
plt.figure(figsize=(12, 5))
plt.plot(y_true[:200], label='Actual Speed', color='blue')
plt.plot(y_pred[:200], label='Predicted Speed', color='orange', linestyle='--')
plt.title('LSTM Traffic Speed Forecasting (15-min ahead)')
plt.xlabel('Time Steps')
plt.ylabel('Speed (mph)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/forecast_plot.png', dpi=150)
plt.show()
print("Forecast plot saved to results/forecast_plot.png")

# Plot training loss
plt.figure(figsize=(8, 4))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Model Training Loss')
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.legend()
plt.tight_layout()
plt.savefig('results/training_loss.png', dpi=150)
plt.show()
print("Training loss plot saved to results/training_loss.png")