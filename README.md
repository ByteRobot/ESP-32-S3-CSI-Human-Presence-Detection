# ⚡ CSI Presence OS
### ESP32-S3 Wi-Fi CSI Human Presence & Pass-By Detection System

<p align="center">

  <img src="https://img.shields.io/badge/ESP32--S3-N16R8-0EA5E9?style=for-the-badge&logo=espressif&logoColor=white" />
  <img src="https://img.shields.io/badge/AI-Random%20Forest-8B5CF6?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Backend-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/Frontend-React-61DAFB?style=for-the-badge&logo=react&logoColor=black" />

</p>

<p align="center">
  <strong>Intelligent. Camera-Free. Real-Time Spatial Awareness.</strong>
</p>

<p align="center">
  A research-driven indoor sensing platform that transforms Wi-Fi Channel State Information (CSI) into real-time human presence and near-field movement intelligence — without cameras, wearables, or dedicated motion sensors.
</p>

<p align="center">
  <a href="https://github.com/ByteRobot/ESP-32-S3-CSI-Human-Presence-Detection">
    <img src="https://img.shields.io/badge/Explore%20Repository-GitHub-181717?style=for-the-badge&logo=github" />
  </a>
</p>

---

## 🖥️ Dashboard Preview

**CSI Presence OS** features a real-time telemetry dashboard designed for monitoring indoor spatial activity, presence transitions, room adaptation, and proximity events.

### Live Spatial Telemetry & Calibration

<p align="center">
  <img src="https://github.com/user-attachments/assets/728e46b1-563c-408b-8cd7-3fcfede42830" width="100%" alt="CSI Presence OS Live Dashboard" />
</p>

### Transition Monitoring & Data Export

<p align="center">
  <img src="https://github.com/user-attachments/assets/5084e263-3d40-4c45-a298-5d7c42798a96" width="100%" alt="CSI Presence OS Transition Log" />
</p>

---

## ✨ Core Capabilities

| Feature | Description |
|:---|:---|
| 📡 Live CSI Streaming | Continuous 2.4 GHz Wi-Fi CSI acquisition through ESP32-S3 |
| 🧠 AI-Based Detection | Random Forest inference using a 158-feature signal representation |
| 🏠 Room Adaptation | Per-room Logistic Regression adapter with baseline fallback |
| 🚶 Pass-By Detection | Near-field movement detection with approximately 1.5 m target range |
| 🎯 Baseline Calibration | One-click environmental baseline calibration |
| 📊 Live Telemetry | Real-time WebSocket-powered monitoring |
| 🔄 Quick Adaptation | Two-step room adaptation with fallback handling |
| 📁 Data Export | Filterable CSV and JSON transition logs |
| 🔌 Offline Monitoring | 2.5-second ESP32 connection watchdog |

---

## 🏗️ System Architecture

The system follows a distributed sensing architecture, connecting embedded hardware, signal-processing pipelines, machine-learning inference, and a real-time web dashboard.

```text
                  ┌─────────────────────────┐
                  │      2.4 GHz Wi-Fi AP   │
                  └────────────┬────────────┘
                               │
                         CSI Measurements
                               │
                  ┌────────────▼────────────┐
                  │     ESP32-S3 N16R8      │
                  │    CSI Data Acquisition │
                  └────────────┬────────────┘
                               │
                         UDP :5555
                               │
                  ┌────────────▼────────────┐
                  │     FASTAPI BACKEND     │
                  │      Python Engine      │
                  ├─────────────────────────┤
                  │ • Signal Sanitization   │
                  │ • Hampel Filtering      │
                  │ • Phase Unwrap/Detrend  │
                  │ • 25-Frame Window       │
                  │ • 158 Feature Extraction│
                  │ • Random Forest Model   │
                  │ • Room Logistic Adapter │
                  │ • Baseline Fallback     │
                  │ • Pass-By Burst Detector│
                  │ • Offline Watchdog      │
                  └────────────┬────────────┘
                               │
                         WebSocket /ws/live
                               │
                  ┌────────────▼────────────┐
                  │      REACT DASHBOARD    │
                  │      CSI PRESENCE OS    │
                  ├─────────────────────────┤
                  │ • Live Spatial Telemetry│
                  │ • Room Profile Switching│
                  │ • Presence Monitoring   │
                  │ • Proximity Alerts      │
                  │ • Calibration Controls  │
                  │ • Transition Analytics  │
                  │ • CSV/JSON Export       │
                  └─────────────────────────┘
```

---

## ⚙️ Technology Stack

<p align="center">
  <img src="https://skillicons.dev/icons?i=python,fastapi,react,vite,js,tailwind,git,github" />
</p>

| Layer | Technologies |
|:---|:---|
| Embedded Hardware | ESP32-S3 N16R8 |
| Wireless Sensing | 2.4 GHz Wi-Fi CSI |
| Communication | UDP, WebSockets |
| Backend | Python, FastAPI |
| Signal Processing | Hampel Filtering, Phase Unwrapping, Detrending |
| Machine Learning | Random Forest, Logistic Regression |
| Frontend | React, Vite |
| Data Visualization | Real-Time Telemetry & Occupancy Charts |
| Data Management | CSV / JSON |

---

## 🔬 Signal Processing & Intelligence Pipeline

Raw CSI measurements are processed through a multi-stage pipeline to extract meaningful environmental and movement information.

**1. CSI Acquisition**

The ESP32-S3 captures Channel State Information from Wi-Fi transmissions and streams the measurements to the backend using UDP.

**2. Signal Sanitization**

The backend applies signal-processing operations to improve measurement quality:

- Hampel filtering for outlier suppression.
- Phase unwrapping.
- Phase detrending.

**3. Feature Extraction**

A 25-frame sliding window generates a structured representation containing 158 features for machine-learning inference.

**4. Presence Classification**

A Random Forest model processes the extracted features to estimate indoor human presence.

**5. Room Adaptation**

A per-room Logistic Regression adapter supports environmental adaptation, with baseline fallback functionality.

**6. Pass-By Detection**

A separate burst-detection mechanism identifies near-field movement events and generates proximity alerts targeting approximately 1.5 metres.

---

## 🎛️ Dashboard & Monitoring

The CSI Presence OS interface provides an integrated environment for real-time sensing and experimental analysis.

### Room Profile Management
- Raw Model
- Room 1
- Drawing Room · ADJ

### Calibration & Adaptation
- One-click baseline calibration.
- Two-step quick room adaptation.
- Automatic fallback handling.

### Live Monitoring
- Live WebSocket connection status.
- Rolling occupancy charts.
- Pass-by proximity alert banner.
- ESP32 offline watchdog.

### Data & Experiment Logs
- Filterable transition history.
- CSV export.
- JSON export.

---

## 🔌 Communication Interfaces

| Interface | Purpose |
|:---|:---|
| UDP Port `5555` | ESP32-S3 CSI data ingestion |
| WebSocket `/ws/live` | Live telemetry transmission |
| FastAPI | Backend inference and API services |
| React + Vite | Interactive monitoring dashboard |

---

## 💻 Hardware Configuration

| Component | Specification |
|:---|:---|
| Microcontroller | ESP32-S3 |
| Board Configuration | N16R8 |
| Wireless Band | 2.4 GHz |
| Sensing Technology | Wi-Fi Channel State Information |
| Communication Protocol | UDP |
| Target Detection | Indoor Presence & Near-Field Pass-By |

---

## 📂 Project Status

<kbd>RESEARCH COMPLETED</kbd> <kbd>LAB PROTOTYPE</kbd> <kbd>ARCHIVED</kbd>

CSI Presence OS is a completed research and laboratory prototype developed for academic experimentation, technical evaluation, and future IEEE research reference.

The implementation demonstrates the potential of single-node 2.4 GHz Wi-Fi CSI for controlled indoor presence sensing and room-level telemetry.

### Research Considerations & Future Directions

Potential improvements for future research and deployment include:

- Active Wi-Fi traffic scheduling.
- AMPDU-disabled link configurations where appropriate.
- Multi-node transmitter/receiver configurations.
- Improved environmental generalization.
- mmWave sensor fusion.
- Extended real-world validation across different indoor environments.

---

<p align="center">

  <img src="https://img.shields.io/badge/Built%20For-Research%20%26%20Innovation-6366F1?style=for-the-badge" />

  <br/><br/>

  **CSI Presence OS**

  *Turning Wi-Fi Signals into Spatial Intelligence.*

  <br/>

  <sub>ESP32-S3 · Wi-Fi CSI · Machine Learning · Real-Time Intelligence</sub>

</p>
