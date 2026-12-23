
# Privacy-Preserving Wi-Fi Sensing for Smart Home Monitoring and Surveillance

## HACKSPRINT 2026 – Phase 2

**Team Number:** 9  
**Team ID:** SL_IOT_MP_01  
**Team Leader:** Ragul S

## 1. Problem Statement

Camera-based home monitoring systems continuously capture images and videos, creating privacy concerns inside homes. Wearable sensors also require users to carry additional devices.

This project explores contactless and privacy-preserving human activity recognition using Wi-Fi Channel State Information (CSI), without cameras or wearable devices.

## 2. Proposed Solution

The system processes Wi-Fi CSI amplitude and phase information using a hybrid CNN-LSTM deep learning model to classify human activities.

CNN (Convolutional Neural Network) extracts important features and patterns from CSI signals, while LSTM (Long Short-Term Memory) learns temporal variations in these features.

The current Phase 2 implementation uses synthetic CSI data for model training, testing, API inference and software simulation.

## 3. Supported Activities

The trained model supports five activity classes:

- Empty
- Entering
- Walking
- Standing
- Leaving

## 4. Technology Stack

### Software and AI
- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Scikit-learn
- Flask
- Streamlit
- HTML, CSS and JavaScript
- Three.js

### Hardware Design
- ESP32-C6 DevKitC-1 (proposed prototype)
- Wi-Fi router
- MPU6050 motion sensor
- Custom carrier PCB designed using KiCad

## 5. System Architecture

Wi-Fi Signal → CSI Collection → Signal Preprocessing → CNN Feature Extraction → LSTM Temporal Learning → Activity Classification → Dashboard.

## 6. Dataset and Model

- Dataset: Synthetic CSI dataset.
- Total windows: 1,000.
- Time steps per window: 200.
- Subcarriers per time step: 30.
- Features: Amplitude and Phase.
- Model input shape: (200, 30, 2).
- Training split: 70%.
- Validation split: 15%.
- Testing split: 15%.
- Reported test accuracy: 98.0%.

**Important:** The 98.0% result was obtained using held-out synthetic test data. It does not represent real-world Wi-Fi sensing accuracy.

## 7. Software Testing

The Flask prediction API accepts synthetic raw CSI windows and performs preprocessing and CNN-LSTM inference.

A separate API smoke test evaluated 25 generated windows:

- Total correct predictions: 23/25.
- Observed accuracy: 92%.

This is a separate raw-input API test and should not be confused with the 98% held-out model test accuracy.

The testing verifies the synthetic data → Flask API → CNN-LSTM prediction pipeline.

It does not validate live ESP32 CSI collection.

## 8. Proposed Hardware Architecture

The planned hardware architecture contains three ESP32-C6 development boards:

- ESP32-C6 #1: Wi-Fi receiving node and MPU6050 sensor hub.
- ESP32-C6 #2: CSI data processing and DSP node.
- ESP32-C6 #3: Proposed CNN-LSTM processing node.
- Wi-Fi router: Wireless signal environment.
- MPU6050: Additional acceleration and gyroscope measurements.

Physical integration, live CSI collection, UART communication validation and embedded CNN-LSTM deployment remain to be verified.

## 9. Project Structure

```text
WiFi_Sensing_Project/
├── dashboard/
│   └── app.py
├── data/
│   ├── generate_csi.py
│   └── synthetic_csi_dataset.csv
├── model/
│   ├── csi_activity_model.keras
│   ├── predict.py
│   ├── prediction_server.py
│   ├── prepare_dataset.py
│   ├── test_prediction_api.py
│   └── train_model.py
├── processing/
│   └── signal_analysis.py
├── results/
│   ├── training_history.png
│   ├── confusion_matrix.png
│   ├── class_performance.png
│   └── classification_report.txt
├── simulation/
│   ├── room_simulation.html
│   ├── room_simulation.py
│   └── room_simulation_ai_stable.html
├── add_temporal_voting.py
├── fix_empty_prediction.py
└── README.md
```

## 10. How to Run

Run the following commands from the project root directory.

### Step 1: Install dependencies

```bash
python -m pip install numpy pandas scikit-learn tensorflow flask streamlit matplotlib plotly
```

### Step 2: Generate synthetic CSI data

```bash
python data/generate_csi.py
```

### Step 3: Process CSI signals

```bash
python processing/signal_analysis.py
```

### Step 4: Prepare the dataset

```bash
python model/prepare_dataset.py
```

### Step 5: Train the CNN-LSTM model

```bash
python model/train_model.py
```

### Step 6: Start the Flask prediction server

```bash
python -u model/prediction_server.py
```

The API runs locally at:

http://127.0.0.1:5000

### Step 7: Start the Streamlit dashboard

Open another terminal:

```bash
python -m streamlit run dashboard/app.py
```

### Step 8: Test the prediction API

With Flask running, execute:

```bash
python model/test_prediction_api.py
```

### Step 9: Start the 3D room simulation

Open another terminal:

```bash
python -m http.server 8000 --directory simulation
```

Open the following address in your browser:

http://127.0.0.1:8000/room_simulation_ai_stable.html

The 3D room simulation is a software demonstration using generated data. It is not a live ESP32 CSI measurement.

## 11. Project Limitations

- Current model training and evaluation use synthetic CSI data.
- Real ESP32 CSI collection has not yet been validated.
- CNN-LSTM deployment on ESP32-C6 requires memory optimisation and embedded testing.
- Hardware architecture is a proposed physical prototype design.
- Real-world accuracy and fall-detection performance have not yet been established.

## 12. Future Scope

- Integrate actual ESP32-C6 CSI collection.
- Validate the system using real indoor movement data.
- Implement and validate communication between the three ESP32 boards.
- Optimise the CNN-LSTM model for edge deployment.
- Improve activity recognition and alert generation.
- Perform real-world testing in different indoor environments.

## 13. Team Members

| No. | Name | Roll Number | Role |
|---|---|---|---|
| 1 | Ragul S | 7376251MZ140 | Team Coordination & System Integration |
| 2 | Sudiksha M | 7376251MZ154 | Research & CSI Data Collection |
| 3 | Gowtham M | 7376251MZ118 | Wi-Fi Hardware & IoT |
| 4 | Gowtham L | 7376251MZ117 | CSI Signal Processing & Preprocessing |
| 5 | Gowtham S | 7376251MZ119 | CNN-LSTM Model Development |
| 6 | Sanjay Kanna M | 7376251MZ147 | Software, Testing & Dashboard |

## 14. Repository

GitHub Repository:

https://github.com/ragulsankar812-dev/wifi-csi-smart-home-monitoring
