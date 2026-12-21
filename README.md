---
title: Cloud-Based Automated Image Moderation Pipeline
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Cloud-Based Automated Image Moderation Pipeline (0-Cost Local AI Edition)

A Flask web application for automated image safety moderation using **local CPU AI inference** (`Falconsai/nsfw_image_detection`), **SQLite** audit logging, a protected **Admin Dashboard**, and **Moderation History**—with **zero paid APIs and zero AWS billing**.

## Features
- **Image Upload & Instant Preview**: Drag-and-drop or file picker (`PNG`, `JPG`, `JPEG`, `WEBP`, `GIF`, up to 10 MB).
- **Local AI Moderation (`Falconsai/nsfw_image_detection`)**: Real CPU inference returning classification label (`normal` / `nsfw`), confidence score, and conservative decisions (**Approved**, **Manual Review**, **Flagged**).
- **Admin Dashboard (`/dashboard`) & History (`/history`)**: Real-time SQLite KPI counts, SVG donut breakdown chart, recent activity, and decision filters.
- **Admin Authentication (`/setup`, `/login`, `/logout`)**: Flask session auth with Werkzeug password hashing and one-time first-admin setup that locks permanently once created.

## Local Setup (Windows)
```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe create_admin.py
.\venv\Scripts\python.exe app.py
```

Open `http://127.0.0.1:5000/` for image moderation and `http://127.0.0.1:5000/login` for the Admin Dashboard.
