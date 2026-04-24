# 🎓 Facial Recognition Attendance System

A single-file Python desktop app with a dark-themed Tkinter GUI that registers
users, captures face images, trains a local model, and marks attendance in real
time — all with zero cloud dependencies.

---

## 📦 Requirements

| Library | Install |
|---|---|
| Python 3.9 + | https://python.org |
| OpenCV | `pip install opencv-python` |
| face_recognition | `pip install face_recognition` |
| NumPy | `pip install numpy` |
| Pandas | `pip install pandas` |
| Pillow | `pip install pillow` |

> **One-liner install:**
> ```
> pip install opencv-python face_recognition numpy pandas pillow
> ```
>
> On macOS you may also need: `brew install cmake`  
> On Linux you may also need: `sudo apt install cmake libboost-python-dev`

---

## 🚀 Quick Start

```bash
python attendance_system.py
```

---

## 🗂️ File Structure (auto-created)

```
project/
├── attendance_system.py   ← the entire application
├── users.json             ← registered user registry
├── attendance.csv         ← attendance log
├── dataset/               ← face images per user
│   └── <roll>_<name>/
│       ├── 001.jpg
│       └── ...
└── trainer/
    └── encodings.pkl      ← trained face encodings
```

---

## 🖱️ Usage Walkthrough

| Step | What to do |
|---|---|
| 1 | Enter **Name** and **Roll Number** in the left panel |
| 2 | Click **Register User** to save the user |
| 3 | Click **Capture Face Dataset** — look at the webcam; 25 images are auto-saved |
| 4 | Repeat steps 1–3 for every person you want to register |
| 5 | Click **Train Model** to build encodings from all captured images |
| 6 | Click **Mark Attendance** to start live recognition; press **Q** to stop |
| 7 | Click **View Attendance** to see the full attendance table |

---

## ⚙️ Tuning

| Constant | Default | Effect |
|---|---|---|
| `IMAGES_PER_USER` | 25 | More images → better accuracy |
| `RECOGNITION_TOL` | 0.50 | Lower → stricter matching (try 0.45–0.55) |
| `FRAME_SCALE` | 0.5 | Higher → more accurate but slower |

Edit these near the top of `attendance_system.py`.

---

## 📋 attendance.csv format

| Name | Roll | Date | Time |
|---|---|---|---|
| Alice | 101 | 2025-06-01 | 09:14:32 |

Duplicate entries for the same Roll on the same Date are automatically prevented.

---

## 🐛 Troubleshooting

**Webcam not opening**  
→ Check that no other app is using the camera. Try changing `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)`.

**`face_recognition` install fails**  
→ You need `cmake` and a C++ compiler. On Windows install CMake + Visual Studio Build Tools.

**"No face found in image" during training**  
→ Ensure images in `dataset/` actually contain a visible face. Re-run capture in good lighting.
