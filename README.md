<div align="center">

# ❄️ Smart Cold Storage Edge-AI System

**Vision-driven feedforward climate control for cold-chain warehouses, running entirely on a Raspberry Pi.**

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-Optimized-005CED?logo=onnx&logoColor=white)
![YOLO](https://img.shields.io/badge/Model-YOLO26--Nano-00FFFF)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)
![Raspberry Pi](https://img.shields.io/badge/Raspberry%20Pi-Edge%20Device-A22846?logo=raspberrypi&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Grade](https://img.shields.io/badge/Graduation%20Project-Excellent%20(A)-gold)

</div>

---

## 📖 Project Overview

**Smart Cold Storage Edge-AI System** is an Edge-AI warehouse monitoring and feedforward control system for smart cold storage facilities. It uses a camera, an ONNX-optimized YOLO model, and dual DHT11 sensors to detect what is happening at the loading dock and to act on it *before* warm air enters the storage area.

### The Problem

Loading bay doors in cold-chain facilities open frequently, which causes **industrial thermal shock**: cold air escapes, warm humid air rushes in, and the refrigeration system over-cycles to recover.

Conventional dock automation is **reactive and context-blind**:

- Infrared sensors and ground loops cannot tell a truck from a pedestrian or a bike.
- HVAC systems react only after an internal thermostat registers a temperature rise, by which point the warm air has already penetrated the space.
- Door timing ignores whether a vehicle is actually docked.

### The Solution

This project replaces the reactive loop with a **perception-driven feedforward loop** on a low-cost edge device. A vision model detects vehicles, people, and door state in real time. The system then triggers the servo gate and air curtain fan proactively, and cross-checks conditions with dual temperature/humidity sensors.

---

## ✨ Key Features

- **Real-time object detection** with an ONNX-optimized YOLO model (YOLO26-Nano), running on-device with no cloud dependency.
- **8-class detection taxonomy:** `bike`, `bus`, `car`, `motorcycle`, `person`, `truck`, `door_close`, `door_open`.
- **Dual DHT11 environmental monitoring** (temperature and humidity) for sensor-level feedback.
- **Automated actuation:** SG90 servo gate and air curtain fan driven by detection results.
- **Feedforward control:** the vision-derived door state feeds a mass-flow and thermal-load model (see below), so the system acts before a temperature excursion occurs.
- **Safety override:** a detected `person` in the clearance zone prevents the gate from closing.
- **Edge-optimized runtime:** ONNX Runtime with graph optimizations and tuned CPU thread allocation.
- **Reproducible dataset pipeline:** two public Roboflow datasets merged via a class-ID remapping script to avoid index collisions.

### Control Model

The door state from the detector (`γ`) is used in a simple thermodynamic estimate:

```
ṁ = ρ_air · A_door · v_draft · γ_state          (mass flow rate, kg/s)
Q̇ = ṁ · C_p · (T_outside − T_internal)          (convective thermal load, kW)
```

where `γ_state = 1` if `door_open` is detected and `0` if `door_close` is detected. Constants (`ρ_air`, `A_door`, `v_draft`, `C_p`) are set in the configuration and should be calibrated to your installation.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    CAM[📷 Camera] --> PI
    S1[🌡️ DHT11 #1] --> PI
    S2[🌡️ DHT11 #2] --> PI

    subgraph PI [Raspberry Pi]
        direction TB
        PRE[Pre-processing<br/>OpenCV] --> INF[YOLO26 Inference<br/>ONNX Runtime]
        INF --> FF[Feedforward Control Logic<br/>State + Thermal Load]
    end

    FF --> SERVO[🚪 SG90 Servo Gate]
    FF --> FAN[🌀 Air Curtain Fan]
```

**Data flow**

1. The camera frame is resized and normalized (OpenCV), then passed to the ONNX YOLO model.
2. Detections are reduced to a system state: truck present, person in bay, door open or closed.
3. Both DHT11 sensors report temperature and humidity to the control logic.
4. The feedforward logic decides gate and fan actions and drives the actuators through GPIO.

---

## 🧰 Hardware & Software Requirements

### Hardware

| Component | Quantity | Purpose |
|---|---|---|
| Raspberry Pi (4 recommended) | 1 | Edge compute node |
| USB / CSI camera | 1 | Video input for detection |
| DHT11 temperature & humidity sensor | 2 | Environmental monitoring |
| SG90 servo motor | 1 | Gate actuation |
| Air curtain fan (with driver/relay) | 1 | Thermal barrier at the door |
| Power supply, jumper wires, breadboard | – | Wiring and power |

> ⚠️ The fan typically needs a relay or transistor driver and its own supply; do not power it directly from a GPIO pin.

### Software

| Category | Technology |
|---|---|
| OS | Raspberry Pi OS |
| Language | Python 3.9+ |
| Inference | ONNX Runtime |
| Model | YOLO26-Nano (exported to ONNX) |
| Vision | OpenCV, NumPy |
| GPIO / Sensors | `gpiozero` or `RPi.GPIO`, `adafruit-circuitpython-dht` |

---

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/slsabeel-ai/Smart-Cold-Storage-Edge-AI.git
cd Smart-Cold-Storage-Edge-AI
```

### 2. Prepare the Raspberry Pi

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3-pip python3-venv libgpiod2
```

### 3. Create a virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install onnxruntime numpy opencv-python-headless \
            gpiozero adafruit-circuitpython-dht
```

> If you keep a `requirements.txt` in the repo, use `pip install -r requirements.txt` instead.

### 4. Add the model

Place your exported ONNX weights in the project (path is configurable):

```
./runs/detect/weights/best.onnx
```

To export your own trained model:

```bash
yolo export model=best.pt format=onnx imgsz=320
```

### 5. Wire the hardware

Connect the DHT11 sensors, SG90 servo signal pin, and air curtain fan relay/driver to the Raspberry Pi GPIO pins according to your pin configuration file.

### 6. Run

```bash
python main.py
```

Stop with `Ctrl + C`; the camera stream and GPIO resources are released on exit.

---

## 📊 Validation Results

Model validation figures reported in the project documentation (laptop GPU, 8-class unified dataset):

| Metric | Value |
|---|---|
| mAP@0.5 (all classes) | 0.705 |
| Inference latency (laptop GPU) | 1.5 ms |

---

## 🚀 Future Enhancements

- Hardware upgrade (e.g. NVIDIA Jetson) for higher frame rates and multi-camera support.
- INT8 quantization for faster CPU inference on the Pi.
- Object tracking (e.g. ByteTrack) to estimate vehicle arrival time from velocity.
- Lightweight vision transformers (e.g. MobileViT) for robustness under variable lighting.
- Upgrade from DHT11 to higher-accuracy sensors for tighter control.
- Remote dashboard, data logging, and scaling across multiple warehouse zones.
- Collecting real cold-storage footage to improve generalization beyond public datasets.

---

## 👥 Contributors & Acknowledgments

**Author**
- **Salsabil Ashraf Ahmed Elhefnawy**: [@slsabeel-ai](https://github.com/slsabeel-ai)

**In collaboration with**
- **Fatma Mahmoud Mohamad Salem**

**Academic context**
Graduation project at **King Salman International University**, Faculty of Computer Science (AI Specialization), Academic Year 2025–2026. Graded **Excellent (A)**.

**Supervisor**
- Dr. Mohammed Badawy

**Acknowledgments**
- [Roboflow Universe](https://universe.roboflow.com/) for the public datasets used in training.
- The Ultralytics, ONNX Runtime, and OpenCV communities for their open-source tooling.

---

## 📄 License

This project is released under the MIT License.
