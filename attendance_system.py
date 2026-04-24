"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         FACIAL RECOGNITION ATTENDANCE SYSTEM                                ║
║         Single-File Python Application                                       ║
║                                                                              ║
║  Dependencies:  opencv-python  face_recognition  numpy  pandas  pillow      ║
║  Run:           python attendance_system.py                                  ║
╚══════════════════════════════════════════════════════════════════════════════╝

INSTALLATION (run once before launching):
    pip install opencv-python face_recognition numpy pandas pillow

USAGE:
    1. Enter Name and Roll Number in the fields.
    2. Click "Register User" to add the user to the database.
    3. Click "Capture Face Dataset" to collect 20+ webcam images.
    4. Click "Train Model" to build face encodings from captured images.
    5. Click "Mark Attendance" to start live recognition and log attendance.
    6. Click "View Attendance" to see the attendance log in a popup table.
"""

# ─────────────────────────────────────────────────────────────────────────────
#  STANDARD LIBRARY
# ─────────────────────────────────────────────────────────────────────────────
import os
import csv
import json
import time
import pickle
import threading
import datetime
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
#  THIRD-PARTY IMPORTS  (with friendly error messages)
# ─────────────────────────────────────────────────────────────────────────────
try:
    import cv2
except ImportError:
    raise SystemExit("❌  OpenCV not found.  Run:  pip install opencv-python")

try:
    import face_recognition
except ImportError:
    raise SystemExit("❌  face_recognition not found.  Run:  pip install face_recognition")

try:
    import numpy as np
except ImportError:
    raise SystemExit("❌  NumPy not found.  Run:  pip install numpy")

try:
    import pandas as pd
except ImportError:
    raise SystemExit("❌  Pandas not found.  Run:  pip install pandas")

try:
    from PIL import Image, ImageTk
except ImportError:
    raise SystemExit("❌  Pillow not found.  Run:  pip install pillow")

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext

# ─────────────────────────────────────────────────────────────────────────────
#  CONSTANTS & PATHS
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).parent
DATASET_DIR     = BASE_DIR / "dataset"
TRAINER_DIR     = BASE_DIR / "trainer"
ATTENDANCE_FILE = BASE_DIR / "attendance.csv"
USERS_FILE      = BASE_DIR / "users.json"
ENCODINGS_FILE  = TRAINER_DIR / "encodings.pkl"

IMAGES_PER_USER = 25          # number of face images to capture
RECOGNITION_TOL = 0.50        # lower  → stricter match (0.4–0.6 recommended)
FRAME_SCALE     = 0.5         # resize frame for faster recognition

# Colour palette (BGR for OpenCV, hex for Tkinter)
CV_GREEN   = (0, 220, 80)
CV_RED     = (0, 60, 220)
CV_YELLOW  = (0, 200, 220)
CV_WHITE   = (255, 255, 255)
CV_DARK    = (20, 20, 20)

TK_BG       = "#0D0F14"
TK_PANEL    = "#161922"
TK_CARD     = "#1E2330"
TK_ACCENT   = "#00E5A0"
TK_ACCENT2  = "#5B7FFF"
TK_RED      = "#FF4B6E"
TK_TEXT     = "#E8EAF0"
TK_MUTED    = "#6B7280"
TK_BORDER   = "#2A3145"


# ─────────────────────────────────────────────────────────────────────────────
#  UTILITY HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def ensure_dirs():
    """Create required directories if they don't exist."""
    DATASET_DIR.mkdir(exist_ok=True)
    TRAINER_DIR.mkdir(exist_ok=True)


def load_users() -> dict:
    """Load the user registry from disk (JSON)."""
    if USERS_FILE.exists():
        with open(USERS_FILE, "r") as f:
            return json.load(f)
    return {}


def save_users(users: dict):
    """Persist the user registry to disk."""
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)


def already_marked(roll: str) -> bool:
    """Return True if *roll* already has an entry for today."""
    today = datetime.date.today().isoformat()
    if not ATTENDANCE_FILE.exists():
        return False
    with open(ATTENDANCE_FILE, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("Roll") == roll and row.get("Date") == today:
                return True
    return False


def mark_attendance(name: str, roll: str):
    """Append one attendance record; skips duplicates for the same day."""
    if already_marked(roll):
        return False  # duplicate
    today    = datetime.date.today().isoformat()
    now_time = datetime.datetime.now().strftime("%H:%M:%S")
    write_header = not ATTENDANCE_FILE.exists()
    with open(ATTENDANCE_FILE, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["Name", "Roll", "Date", "Time"])
        if write_header:
            writer.writeheader()
        writer.writerow({"Name": name, "Roll": roll, "Date": today, "Time": now_time})
    return True


def load_encodings() -> tuple[list, list]:
    """Load saved face encodings and corresponding labels."""
    if ENCODINGS_FILE.exists():
        with open(ENCODINGS_FILE, "rb") as f:
            data = pickle.load(f)
        return data["encodings"], data["labels"]
    return [], []


# ─────────────────────────────────────────────────────────────────────────────
#  CORE LOGIC FUNCTIONS  (run in background threads to keep GUI responsive)
# ─────────────────────────────────────────────────────────────────────────────
def capture_face_dataset(name: str, roll: str, log_callback, done_callback):
    """
    Open webcam, detect faces with OpenCV Haar-cascade, save cropped face
    images to  dataset/<roll_name>/  until IMAGES_PER_USER are collected.
    """
    ensure_dirs()
    user_dir = DATASET_DIR / f"{roll}_{name}"
    user_dir.mkdir(exist_ok=True)

    # Use OpenCV's bundled Haar cascade for speed during capture
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade  = cv2.CascadeClassifier(cascade_path)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        log_callback("❌  Cannot open webcam.")
        done_callback(False)
        return

    count      = 0
    frame_idx  = 0
    log_callback(f"📷  Capturing {IMAGES_PER_USER} images for {name} …  Look at the camera.")

    while count < IMAGES_PER_USER:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        gray   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces  = face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(80, 80))

        for (x, y, w, h) in faces:
            count += 1
            face_img = frame[y:y+h, x:x+w]
            img_path = user_dir / f"{count:03d}.jpg"
            cv2.imwrite(str(img_path), face_img)

            # Draw feedback on live window
            cv2.rectangle(frame, (x, y), (x+w, y+h), CV_GREEN, 2)
            cv2.putText(frame, f"{count}/{IMAGES_PER_USER}", (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, CV_GREEN, 2)

        cv2.putText(frame, f"Capturing: {name}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, CV_YELLOW, 2)
        cv2.imshow("📸  Capture Dataset  (press Q to cancel)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            log_callback("⚠️  Capture cancelled by user.")
            break

    cap.release()
    cv2.destroyAllWindows()

    if count >= IMAGES_PER_USER:
        log_callback(f"✅  Captured {count} images.  Saved to dataset/{roll}_{name}/")
        done_callback(True)
    else:
        log_callback(f"⚠️  Only {count} images captured.  Re-run for better accuracy.")
        done_callback(count > 0)


def train_model(log_callback, done_callback):
    """
    Walk through dataset/, compute face_recognition encodings for every image,
    and persist the result as trainer/encodings.pkl.
    """
    ensure_dirs()
    log_callback("🧠  Training started …  This may take a minute.")
    encodings_list = []
    labels_list    = []
    skipped        = 0
    processed      = 0

    for user_folder in sorted(DATASET_DIR.iterdir()):
        if not user_folder.is_dir():
            continue
        label = user_folder.name          # e.g.  "101_Alice"
        images = list(user_folder.glob("*.jpg")) + list(user_folder.glob("*.png"))
        log_callback(f"   Processing {label}  ({len(images)} images) …")

        for img_path in images:
            img = face_recognition.load_image_file(str(img_path))
            encs = face_recognition.face_encodings(img)
            if encs:
                encodings_list.append(encs[0])
                labels_list.append(label)
                processed += 1
            else:
                skipped += 1

    if not encodings_list:
        log_callback("❌  No face encodings found.  Capture dataset first.")
        done_callback(False)
        return

    with open(ENCODINGS_FILE, "wb") as f:
        pickle.dump({"encodings": encodings_list, "labels": labels_list}, f)

    log_callback(f"✅  Training complete!  {processed} encodings, {skipped} skipped.")
    log_callback(f"   Model saved to  trainer/encodings.pkl")
    done_callback(True)


def mark_attendance_live(log_callback, done_callback):
    """
    Real-time face recognition loop.
    - Loads saved encodings.
    - Resizes every frame for speed.
    - Displays bounding boxes + name overlay.
    - Marks attendance on first recognition; suppresses duplicates.
    - Press Q to quit.
    """
    known_encs, known_labels = load_encodings()
    if not known_encs:
        log_callback("❌  No trained model found.  Train the model first.")
        done_callback(False)
        return

    # Build a quick roll→name lookup from labels like "101_Alice"
    users = load_users()
    marked_this_session = set()   # track within-session to avoid spam logs

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        log_callback("❌  Cannot open webcam.")
        done_callback(False)
        return

    log_callback("🎥  Live recognition started.  Press  Q  to stop.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ── Resize for speed ──────────────────────────────────────────────
        small  = cv2.resize(frame, (0, 0), fx=FRAME_SCALE, fy=FRAME_SCALE)
        rgb    = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        # ── Detect + encode ───────────────────────────────────────────────
        locations = face_recognition.face_locations(rgb, model="hog")
        encodings = face_recognition.face_encodings(rgb, locations)

        for enc, loc in zip(encodings, locations):
            distances = face_recognition.face_distance(known_encs, enc)
            best_idx  = int(np.argmin(distances)) if len(distances) else -1

            if best_idx >= 0 and distances[best_idx] <= RECOGNITION_TOL:
                label   = known_labels[best_idx]          # e.g. "101_Alice"
                parts   = label.split("_", 1)
                roll    = parts[0]
                name    = parts[1] if len(parts) > 1 else label
                color   = CV_GREEN
                display = f"{name} ({roll})"

                # Mark attendance (once per session + once per day)
                if roll not in marked_this_session:
                    success = mark_attendance(name, roll)
                    marked_this_session.add(roll)
                    if success:
                        log_callback(f"✅  Attendance marked:  {name}  [{roll}]")
                    else:
                        log_callback(f"ℹ️   Already marked today:  {name}  [{roll}]")
            else:
                display = "Unknown"
                color   = CV_RED

            # ── Scale coords back to original frame size ──────────────────
            top, right, bottom, left = [int(v / FRAME_SCALE) for v in loc]
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

            # Label background pill
            label_w  = cv2.getTextSize(display, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)[0][0]
            cv2.rectangle(frame, (left, bottom - 30), (left + label_w + 12, bottom), color, cv2.FILLED)
            cv2.putText(frame, display, (left + 6, bottom - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, CV_DARK, 2)

        # ── HUD overlay ───────────────────────────────────────────────────
        ts = datetime.datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
        cv2.putText(frame, ts, (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, CV_WHITE, 1)
        cv2.putText(frame, "Press Q to stop", (10, frame.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, CV_YELLOW, 1)

        cv2.imshow("🎥  Attendance Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    log_callback("🛑  Recognition stopped.")
    done_callback(True)


# ─────────────────────────────────────────────────────────────────────────────
#  GUI APPLICATION
# ─────────────────────────────────────────────────────────────────────────────
class AttendanceApp(tk.Tk):
    """Main Tkinter application window."""

    def __init__(self):
        super().__init__()
        ensure_dirs()
        self.title("Facial Recognition Attendance System")
        self.resizable(False, False)
        self._busy = False           # prevent concurrent operations
        self._build_ui()
        self._center_window()

    # ── Layout ───────────────────────────────────────────────────────────────
    def _build_ui(self):
        self.configure(bg=TK_BG)

        # ── Outer container ──────────────────────────────────────────────
        root_frame = tk.Frame(self, bg=TK_BG, padx=28, pady=24)
        root_frame.pack(fill="both", expand=True)

        # ── Header ───────────────────────────────────────────────────────
        hdr = tk.Frame(root_frame, bg=TK_BG)
        hdr.pack(fill="x", pady=(0, 20))

        dot_canvas = tk.Canvas(hdr, width=38, height=38,
                               bg=TK_BG, highlightthickness=0)
        dot_canvas.pack(side="left", padx=(0, 12))
        dot_canvas.create_oval(4, 4, 34, 34, fill=TK_ACCENT, outline="")
        dot_canvas.create_oval(14, 14, 24, 24, fill=TK_BG, outline="")

        title_block = tk.Frame(hdr, bg=TK_BG)
        title_block.pack(side="left")
        tk.Label(title_block, text="ATTENDANCE SYSTEM",
                 font=("Courier", 18, "bold"),
                 fg=TK_ACCENT, bg=TK_BG).pack(anchor="w")
        tk.Label(title_block, text="Facial Recognition  ·  AI Powered",
                 font=("Courier", 9),
                 fg=TK_MUTED, bg=TK_BG).pack(anchor="w")

        # Live clock
        self._clock_var = tk.StringVar()
        tk.Label(hdr, textvariable=self._clock_var,
                 font=("Courier", 10), fg=TK_MUTED, bg=TK_BG).pack(
                     side="right", anchor="e")
        self._update_clock()

        # Separator
        tk.Frame(root_frame, bg=TK_BORDER, height=1).pack(fill="x", pady=(0, 20))

        # ── Two-column layout ────────────────────────────────────────────
        columns = tk.Frame(root_frame, bg=TK_BG)
        columns.pack(fill="both", expand=True)

        left  = tk.Frame(columns, bg=TK_BG, width=300)
        left.pack(side="left", fill="y", padx=(0, 20))
        left.pack_propagate(False)

        right = tk.Frame(columns, bg=TK_BG)
        right.pack(side="left", fill="both", expand=True)

        # ── LEFT: Input card ─────────────────────────────────────────────
        self._build_input_card(left)
        self._build_action_buttons(left)
        self._build_stats_card(left)

        # ── RIGHT: Log + status bar ──────────────────────────────────────
        self._build_log_panel(right)

    def _card(self, parent, title: str) -> tk.Frame:
        """Helper: returns a styled card frame with a label."""
        wrapper = tk.Frame(parent, bg=TK_BG)
        wrapper.pack(fill="x", pady=(0, 14))

        tk.Label(wrapper, text=title.upper(),
                 font=("Courier", 8, "bold"),
                 fg=TK_MUTED, bg=TK_BG).pack(anchor="w", pady=(0, 6))

        card = tk.Frame(wrapper, bg=TK_CARD,
                        highlightbackground=TK_BORDER,
                        highlightthickness=1,
                        padx=16, pady=14)
        card.pack(fill="x")
        return card

    def _build_input_card(self, parent):
        card = self._card(parent, "User Details")

        # Name field
        tk.Label(card, text="Full Name", font=("Courier", 9),
                 fg=TK_MUTED, bg=TK_CARD).pack(anchor="w")
        self.name_var = tk.StringVar()
        name_entry = tk.Entry(card, textvariable=self.name_var,
                              font=("Courier", 12),
                              bg="#252B3A", fg=TK_TEXT,
                              insertbackground=TK_ACCENT,
                              relief="flat", bd=0)
        name_entry.pack(fill="x", pady=(4, 12), ipady=8)
        tk.Frame(card, bg=TK_BORDER, height=1).pack(fill="x", pady=(0, 10))

        # Roll field
        tk.Label(card, text="Roll Number", font=("Courier", 9),
                 fg=TK_MUTED, bg=TK_CARD).pack(anchor="w")
        self.roll_var = tk.StringVar()
        roll_entry = tk.Entry(card, textvariable=self.roll_var,
                              font=("Courier", 12),
                              bg="#252B3A", fg=TK_TEXT,
                              insertbackground=TK_ACCENT,
                              relief="flat", bd=0)
        roll_entry.pack(fill="x", pady=(4, 0), ipady=8)

    def _build_action_buttons(self, parent):
        card = self._card(parent, "Actions")

        # Button specs:  (label, accent_color, command)
        buttons = [
            ("⊕  Register User",          TK_ACCENT,  self._register_user),
            ("◉  Capture Face Dataset",    TK_ACCENT2, self._capture_dataset),
            ("⬡  Train Model",             "#FFB547",  self._train_model),
            ("▶  Mark Attendance",         TK_ACCENT,  self._mark_attendance),
            ("≡  View Attendance",         TK_MUTED,   self._view_attendance),
        ]

        for label, color, cmd in buttons:
            btn = tk.Button(
                card, text=label,
                font=("Courier", 10, "bold"),
                bg=TK_PANEL, fg=color,
                activebackground=TK_BORDER,
                activeforeground=color,
                relief="flat", bd=0,
                cursor="hand2",
                padx=10, pady=9,
                command=cmd,
                anchor="w"
            )
            btn.pack(fill="x", pady=3)
            # Hover effect
            btn.bind("<Enter>", lambda e, b=btn, c=color: b.configure(
                bg=color, fg=TK_DARK if color != TK_MUTED else TK_TEXT))
            btn.bind("<Leave>", lambda e, b=btn, c=color: b.configure(
                bg=TK_PANEL, fg=c))

    def _build_stats_card(self, parent):
        card = self._card(parent, "Summary")
        self._stat_users = tk.StringVar(value="—")
        self._stat_today = tk.StringVar(value="—")

        for label, var in [("Registered Users", self._stat_users),
                           ("Marked Today",     self._stat_today)]:
            row = tk.Frame(card, bg=TK_CARD)
            row.pack(fill="x", pady=4)
            tk.Label(row, text=label, font=("Courier", 9),
                     fg=TK_MUTED, bg=TK_CARD).pack(side="left")
            tk.Label(row, textvariable=var, font=("Courier", 12, "bold"),
                     fg=TK_ACCENT, bg=TK_CARD).pack(side="right")

        self._refresh_stats()

    def _build_log_panel(self, parent):
        tk.Label(parent, text="ACTIVITY LOG",
                 font=("Courier", 8, "bold"),
                 fg=TK_MUTED, bg=TK_BG).pack(anchor="w", pady=(0, 6))

        log_frame = tk.Frame(parent, bg=TK_CARD,
                             highlightbackground=TK_BORDER,
                             highlightthickness=1)
        log_frame.pack(fill="both", expand=True)

        self.log_text = scrolledtext.ScrolledText(
            log_frame,
            font=("Courier", 10),
            bg=TK_CARD, fg=TK_TEXT,
            insertbackground=TK_ACCENT,
            selectbackground=TK_ACCENT2,
            relief="flat", bd=0,
            padx=12, pady=10,
            wrap="word",
            state="disabled",
        )
        self.log_text.pack(fill="both", expand=True)

        # Tag colours for different log levels
        self.log_text.tag_config("success", foreground=TK_ACCENT)
        self.log_text.tag_config("error",   foreground=TK_RED)
        self.log_text.tag_config("info",    foreground=TK_ACCENT2)
        self.log_text.tag_config("warn",    foreground="#FFB547")
        self.log_text.tag_config("muted",   foreground=TK_MUTED)

        # Status bar
        self._status_var = tk.StringVar(value="Ready")
        status_bar = tk.Frame(parent, bg=TK_PANEL,
                              highlightbackground=TK_BORDER,
                              highlightthickness=1)
        status_bar.pack(fill="x", pady=(8, 0))
        self._progress = ttk.Progressbar(status_bar, mode="indeterminate",
                                         length=180)
        self._progress.pack(side="right", padx=10, pady=6)
        tk.Label(status_bar, textvariable=self._status_var,
                 font=("Courier", 9), fg=TK_MUTED,
                 bg=TK_PANEL, padx=12).pack(side="left", pady=6)

        self._log("Facial Recognition Attendance System ready.", "info")
        self._log("Enter Name + Roll Number and click an action.", "muted")

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _center_window(self):
        self.update_idletasks()
        w, h = 860, 600
        sw   = self.winfo_screenwidth()
        sh   = self.winfo_screenheight()
        self.geometry(f"{w}x{h}+{(sw-w)//2}+{(sh-h)//2}")

    def _update_clock(self):
        self._clock_var.set(datetime.datetime.now().strftime("%a %d %b  %H:%M:%S"))
        self.after(1000, self._update_clock)

    def _log(self, msg: str, level: str = ""):
        """Thread-safe log append."""
        tag = level or ""
        ts  = datetime.datetime.now().strftime("%H:%M:%S")

        def _do():
            self.log_text.config(state="normal")
            self.log_text.insert("end", f"[{ts}]  {msg}\n", tag)
            self.log_text.config(state="disabled")
            self.log_text.see("end")

        self.after(0, _do)

    def _set_status(self, msg: str, busy: bool = False):
        def _do():
            self._status_var.set(msg)
            if busy:
                self._progress.start(12)
            else:
                self._progress.stop()

        self.after(0, _do)

    def _get_inputs(self) -> tuple[str, str] | None:
        name = self.name_var.get().strip()
        roll = self.roll_var.get().strip()
        if not name or not roll:
            messagebox.showwarning("Missing Input",
                                   "Please enter both Name and Roll Number.")
            return None
        return name, roll

    def _refresh_stats(self):
        users = load_users()
        self._stat_users.set(str(len(users)))

        today = datetime.date.today().isoformat()
        count = 0
        if ATTENDANCE_FILE.exists():
            with open(ATTENDANCE_FILE, "r") as f:
                reader = csv.DictReader(f)
                count  = sum(1 for row in reader if row.get("Date") == today)
        self._stat_today.set(str(count))
        self.after(10_000, self._refresh_stats)   # refresh every 10 s

    def _run_in_thread(self, target, *args):
        """Spawn *target* in a daemon thread."""
        t = threading.Thread(target=target, args=args, daemon=True)
        t.start()

    # ── Button Handlers ───────────────────────────────────────────────────────
    def _register_user(self):
        result = self._get_inputs()
        if not result:
            return
        name, roll = result

        users = load_users()
        if roll in users:
            messagebox.showwarning("Duplicate",
                                   f"Roll {roll} is already registered as '{users[roll]}'.")
            return

        users[roll] = name
        save_users(users)
        self._log(f"User registered: {name}  [Roll: {roll}]", "success")
        messagebox.showinfo("Registered", f"✅  {name} (Roll: {roll}) registered successfully!")
        self._refresh_stats()

    def _capture_dataset(self):
        if self._busy:
            messagebox.showinfo("Busy", "Another operation is in progress.")
            return
        result = self._get_inputs()
        if not result:
            return
        name, roll = result
        users = load_users()
        if roll not in users:
            messagebox.showwarning("Not Registered",
                                   "Register the user first before capturing dataset.")
            return

        self._busy = True
        self._set_status("Capturing dataset …", busy=True)

        def _done(ok):
            self._busy = False
            self._set_status("Ready")
            if ok:
                messagebox.showinfo("Done", f"✅  Dataset captured for {name}.")

        self._run_in_thread(capture_face_dataset, name, roll, self._log, _done)

    def _train_model(self):
        if self._busy:
            messagebox.showinfo("Busy", "Another operation is in progress.")
            return

        self._busy = True
        self._set_status("Training model …", busy=True)

        def _done(ok):
            self._busy = False
            self._set_status("Ready")
            if ok:
                messagebox.showinfo("Training Complete",
                                    "✅  Model trained and saved to trainer/encodings.pkl")
            else:
                messagebox.showerror("Training Failed",
                                     "No faces found.  Capture dataset first.")

        self._run_in_thread(train_model, self._log, _done)

    def _mark_attendance(self):
        if self._busy:
            messagebox.showinfo("Busy", "Another operation is in progress.")
            return

        self._busy = True
        self._set_status("Recognition running …", busy=True)

        def _done(ok):
            self._busy = False
            self._set_status("Ready")
            self._refresh_stats()

        self._run_in_thread(mark_attendance_live, self._log, _done)

    def _view_attendance(self):
        """Open a popup window showing the full attendance CSV."""
        if not ATTENDANCE_FILE.exists():
            messagebox.showinfo("No Records", "No attendance records found yet.")
            return

        try:
            df = pd.read_csv(ATTENDANCE_FILE)
        except Exception as e:
            messagebox.showerror("Error", f"Could not read attendance file:\n{e}")
            return

        # ── Popup window ──────────────────────────────────────────────────
        popup = tk.Toplevel(self)
        popup.title("Attendance Records")
        popup.configure(bg=TK_BG)
        popup.geometry("700x450")
        popup.resizable(True, True)

        # Title row
        hdr = tk.Frame(popup, bg=TK_BG, padx=20, pady=14)
        hdr.pack(fill="x")
        tk.Label(hdr, text="ATTENDANCE RECORDS",
                 font=("Courier", 13, "bold"),
                 fg=TK_ACCENT, bg=TK_BG).pack(side="left")
        tk.Label(hdr, text=f"{len(df)} entries",
                 font=("Courier", 9),
                 fg=TK_MUTED, bg=TK_BG).pack(side="right")

        # Treeview
        tv_frame = tk.Frame(popup, bg=TK_BG, padx=20, pady=(0, 16))
        tv_frame.pack(fill="both", expand=True)

        style = ttk.Style(popup)
        style.theme_use("clam")
        style.configure("Dark.Treeview",
                         background=TK_CARD,
                         foreground=TK_TEXT,
                         fieldbackground=TK_CARD,
                         rowheight=28,
                         font=("Courier", 10))
        style.configure("Dark.Treeview.Heading",
                         background=TK_PANEL,
                         foreground=TK_ACCENT,
                         font=("Courier", 10, "bold"))
        style.map("Dark.Treeview",
                  background=[("selected", TK_ACCENT2)],
                  foreground=[("selected", TK_TEXT)])

        cols = list(df.columns)
        tv   = ttk.Treeview(tv_frame, columns=cols,
                            show="headings", style="Dark.Treeview")

        for col in cols:
            tv.heading(col, text=col)
            tv.column(col, width=140, anchor="center")

        # Alternate row colours
        tv.tag_configure("odd",  background="#1A2030")
        tv.tag_configure("even", background=TK_CARD)

        for i, row in df.iterrows():
            tag = "odd" if i % 2 == 0 else "even"
            tv.insert("", "end", values=list(row), tags=(tag,))

        sb = ttk.Scrollbar(tv_frame, orient="vertical",   command=tv.yview)
        sb2= ttk.Scrollbar(tv_frame, orient="horizontal", command=tv.xview)
        tv.configure(yscrollcommand=sb.set, xscrollcommand=sb2.set)

        tv.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")
        sb2.grid(row=1, column=0, sticky="ew")
        tv_frame.rowconfigure(0, weight=1)
        tv_frame.columnconfigure(0, weight=1)


# ─────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = AttendanceApp()
    app.mainloop()
