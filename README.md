# EKG analysis API

[![Python](https://img.shields.io/badge/python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.x-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)

A FastAPI service that accepts an ECG recording, runs beat classification and related signal processing, and returns a PDF report.

## Overview

`app.py` (and a similar `base_app.py`) load two models at startup: a Keras beat classifier (`best_beat_model.keras`) and a PyTorch HeartGPT / ECGPT checkpoint (`ECGPT_AF_1k_iters.pth`). A `POST /process_ecg` endpoint takes a signal, classifies beats into AAMI labels (N, S, V, F, Q), and builds a PDF. Signal helpers come from packages such as `biobss`, `wfdb`, and `biosppy`. The trained weights are **not** in this repository.

`app.py` and `base_app.py` are two versions of the same service; use `app.py` unless you have a reason to run the earlier copy.

## Features

- `POST /process_ecg` — process a recording and return a PDF
- Keras beat model plus a PyTorch ECGPT/HeartGPT checkpoint
- AAMI beat classes N, S, V, F, Q
- Designed around 30-second ECG segments
- PDF report generation

## Tech stack

Python, FastAPI, uvicorn, Keras / TensorFlow, PyTorch, NumPy, SciPy, pandas, matplotlib, reportlab / PDF tooling, `biobss`, `wfdb`, `biosppy`. There is no `requirements.txt`; install the imports used by `app.py` in your environment.

## Project structure

```
.
├── app.py                   # FastAPI service (preferred)
├── base_app.py              # Earlier variant of the same API
└── (model files, not committed)
    ├── best_beat_model.keras
    └── ECGPT_AF_1k_iters.pth
```

Place the two model files next to the app (or update the load paths in `app.py`) before starting the server.

## Setup

**Prerequisites:** Python 3, and the two trained model files listed above.

```bash
git clone https://github.com/puneetgani/ekgAPI.git
cd ekgAPI
python -m venv .venv
source .venv/bin/activate
pip install fastapi uvicorn tensorflow keras torch numpy scipy pandas matplotlib wfdb biosppy reportlab
# Also install biobss (and any other imports used in app.py) as needed.
```

No API keys are required for the default service. The model files themselves are not published here.

## Usage

```bash
python app.py
# or
uvicorn app:app --host 0.0.0.0 --port 8000
```

The server listens on port 8000. Send a request to `POST /process_ecg` with the ECG payload expected by `app.py`.

## Data & models

`best_beat_model.keras` and `ECGPT_AF_1k_iters.pth` are **not** included. Training data and example recordings are also not included. You need your own copies of the checkpoints to run the API.

## Disclaimer

This project is for research and engineering experiments only. It is **not** a medical device and is **not for clinical use**. Do not use it to diagnose or treat patients.


Created by [Puneet Gani](https://github.com/puneetgani).
