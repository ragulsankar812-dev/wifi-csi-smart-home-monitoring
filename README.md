
# PRIVACY-PRESERVING WI-FI SENSING FOR SMART HOME MONITORING AND SURVEILLANCE

## Problem Statement

Traditional camera-based monitoring systems continuously record images and videos, creating privacy concerns inside homes. Wearable sensors also require users to carry additional devices. Therefore, there is a need for a contactless and privacy-preserving monitoring system that can recognize human activities without cameras or wearable devices.

## Description

Our project proposes a privacy-preserving smart-home monitoring system using Wi-Fi Channel State Information (CSI) and a hybrid CNN + LSTM deep learning model.

When a person moves inside a room, the Wi-Fi signal changes. These signal changes are collected as CSI data and processed using a deep learning model.

CNN (Convolutional Neural Network) extracts important features and patterns from CSI signals, while LSTM (Long Short-Term Memory) learns how these features change over time.

The combined CNN + LSTM model aims to recognize human activities such as presence, standing, sitting, walking, lying and falling.

The system provides camera-free and contactless monitoring, making it useful for elderly people, people living alone and smart-home users.

**System Workflow:**

Wi-Fi Router → CSI Collection → Preprocessing → CNN Feature Extraction → LSTM Temporal Learning → Activity Classification → Alert / Dashboard.

## Key Features

- Camera-free human activity recognition.
- Wi-Fi CSI-based sensing.
- Contactless monitoring without wearable devices.
- CNN-based feature extraction.
- LSTM-based temporal learning.
- Human activity classification.
- Abnormal activity and fall detection.
- Alert generation for abnormal activities.

## Technologies Used

**Hardware:**
- Wi-Fi Router
- ESP32 / CSI-capable device
- Computer / Edge device

**Software and AI:**
- Python
- NumPy
- Pandas
- Convolutional Neural Network (CNN)
- Long Short-Term Memory (LSTM)
- Deep Learning
- Wi-Fi Channel State Information (CSI)

## Tools Used

- Git and GitHub for version control and project management.
- Python development environment for programming.
- CSI-capable Wi-Fi hardware for signal collection.
- Data processing and deep learning tools for model development and testing.

## Team Members

**Team Number:** 9  
**Team ID:** SL_IOT_MP_01  
**Team Leader:** Ragul S

| S.No. | Name | Roll Number | Role |
|---|---|---|---|
| 1 | Ragul S | 7376251MZ140 | Team Coordination & System Integration |
| 2 | Sudiksha M | 7376251MZ154 | Research & CSI Data Collection |
| 3 | Gowtham M | 7376251MZ118 | Wi-Fi Hardware & IoT |
| 4 | Gowtham L | 7376251MZ117 | CSI Signal Processing & Preprocessing |
| 5 | Gowtham S | 7376251MZ119 | CNN + LSTM Model Development |
| 6 | Sanjay Kanna M | 7376251MZ147 | Software, Testing & Dashboard |

## How to Run

To be added.

The hardware setup, CSI data collection, preprocessing, CNN + LSTM model integration and dashboard implementation will be documented as the project progresses.
