# 🎯 ProjectilePath — Real‑Time Object Trajectory Prediction

Laptop webcam → detect, track, and predict a thrown object's path in real time. Built with Python + OpenCV, featuring hybrid tracking (CSRT/KCF + Optical Flow), physics‑based trajectory fitting, and polished overlays.

## ✨ Features
- 🔍 Color‑based detection with tweakable HSV ranges
- 🎯 Hybrid tracking (CSRT/KCF + Optical Flow) for robust motion
- 📈 Physics prediction (projectile model) with future path visualization
- 🧭 Interactive calibration (pixel ↔ meter) via two clicks
- 🧊 Polished UI panel with FPS, trail length, and landing estimate
- 🧪 Debug mask window and manual ROI selection for tricky objects

## 🚀 Quickstart
1) Install dependencies:
```bash
pip install -r requirements.txt
```
2) Run the app:
```bash
python -m src.main
```

## 🎮 Controls
- q: Quit
- r: Reset tracker/prediction
- c: Start calibration (click 2 points that are ~0.3 m apart)
- ESC: Cancel calibration
- m: Toggle debug mask window
- s: Manual ROI selection to init tracker if auto‑detection fails

## 🛠 Tips for Better Tracking
- Prefer a mid‑size, high‑contrast object (e.g., colored ball). Small dark objects (like erasers) are harder; use strong lighting and a plain background.
- Press m to view the detection mask and adjust object color or lighting accordingly.
- If auto‑detection doesn't pick it up, press s and drag a box around the object to seed the tracker.
- Use c to calibrate when you care about real‑world scaling (pixel ↔ meter).

## 📦 Project Structure
```text
src/
  main.py              # entry point
  physics/             # kinematics & predictor
  vision/              # detection, tracking, calibration
  viz/                 # overlays & panels
  utils/               # config, timing, filters, geometry
```

## ⚖️ License
MIT — see LICENSE.

## 💡 Roadmap
- Landing time/angle/speed labels (world units)
- Virtual “Paper Toss” mini‑game with scoring
- Optional YOLO‑based detector for generic objects

---
Made with ❤️ for real‑time CV and physics.

