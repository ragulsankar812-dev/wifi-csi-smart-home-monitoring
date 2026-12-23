
# Privacy-Preserving Wi-Fi Sensing for Smart Home Monitoring and Surveillance

## HACKSPRINT 2026 – Phase 2

**Team Number:** 9  
**Team ID:** SL_IOT_MP_01  
**Team Leader:** Ragul S

## Problem Statement
Camera-based home monitoring creates privacy concerns. This project explores contactless human activity recognition using Wi-Fi Channel State Information (CSI), without requiring cameras or wearable devices.

## Proposed Solution
The system processes Wi-Fi CSI amplitude and phase information using a hybrid CNN-LSTM deep learning model to classify human activities.

## Supported Activities
- Empty
- Entering
- Walking
- Standing
- Leaving

## Technology Stack
- Python
- TensorFlow / Keras
- NumPy and Pandas
- Scikit-learn
- Flask
- Streamlit
- HTML, CSS and JavaScript
- Three.js
- KiCad

## System Architecture
Wi-Fi signal → CSI data → Signal preprocessing → CNN feature extraction → LSTM temporal learning → Activity classification → Dashboard.

## Dataset and Model
- 1,000 synthetic CSI windows.
- Each window contains 200 time steps and 30 subcarriers.
- Features: amplitude and phase.
- Input shape: (200, 30, 2).
- Dataset split: 70% training, 15% validation and 15% testing.
- Reported test accuracy: 98% on held-out synthetic data.

**Important:** These results are from synthetic CSI data and do not represent real-world ESP32 sensing accuracy.

## Software Testing
The Flask API accepts raw synthetic CSI windows and performs preprocessing and model inference.

A separate API smoke test evaluated 25 generated windows. The observed result was 23/25 correct (92%) in that test run.

## Hardware Architecture (Proposed)
- ESP32-C6 #1: Wi-Fi receiver and MPU6050 sensor hub.
- ESP32-C6 #2: CSI processing and digital signal processing.
- ESP32-C6 #3: Proposed CNN-LSTM processing node.
- Wi-Fi router: Wireless signal environment.
- MPU6050: Additional motion measurements.

Physical integration, live CSI collection and embedded CNN-LSTM deployment remain to be validated.

## Project Structure
```text
WiFi_Sensing_Project/
├── dashboard/
├── data/
├── model/
├── processing/
├── results/
├── simulation/
├── add_temporal_voting.py
├── fix_empty_prediction.py
└── README.md
```

## How to Run

Install required Python packages:
```bash
pip install numpy pandas scikit-learn tensorflow flask streamlit matplotlib plotly
```

Generate synthetic data:
```bash
python data/generate_csi.py
```

Process CSI signals:
```bash
python processing/signal_analysis.py
```

Prepare the dataset:
```bash
python model/prepare_dataset.py
```

Train the model:
```bash
python model/train_model.py
```

Start the Flask prediction server:
```bash
python -u model/prediction_server.py
```

In another terminal, start the dashboard:
```bash
python -m streamlit run dashboard/app.py
```

Run the API test while Flask is running:
```bash
python model/test_prediction_api.py
```

Run the room simulation:
```bash
python -m http.server 8000 --directory simulation
```

Open:
http://127.0.0.1:8000/room_simulation_ai_stable.html

## Project Limitations
- Current model evaluation uses synthetic CSI data.
- Real ESP32 CSI collection has not yet been validated.
- CNN-LSTM deployment on ESP32-C6 requires embedded optimisation and testing.
- Hardware architecture is a proposed prototype design.

## Future Scope
- Integrate actual ESP32-C6 CSI collection.
- Validate the system using real indoor movement data.
- Optimise the CNN-LSTM for edge deployment.
- Improve activity recognition and alert generation.

## Team Members

| No. | Name | Roll Number |
|---|---|---|
| 1 | Ragul S | 7376251MZ140 |
| 2 | Sudiksha M | 7376251MZ154 |
| 3 | Gowtham M | 7376251MZ118 |
| 4 | Gowtham L | 7376251MZ117 |
| 5 | Gowtham S | 7376251MZ119 |
| 6 | Sanjay Kanna M | 7376251MZ147 |

## Repository
https://github.com/ragulsankar812-dev/wifi-csi-smart-home-monitoring
