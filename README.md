# test_face_recognition — AI Face Recognition Attendance System

An AI-powered attendance management system built with **Python, OpenCV (LBPH), Tkinter, SQLite, and Flask**. It captures student facial data via webcam, trains a local recognition model, logs attendance automatically with multi-frame voting, and syncs live with a web dashboard.

## Features
- **Student Management:** Register, search, view, and delete student records with duplicate roll-number protection.
- **Face Enrollment & Training:** Captures 30 normalized grayscale face samples per student and trains a Local Binary Patterns Histograms (LBPH) recognizer.
- **Real-Time AI Recognition:** Uses multi-frame confidence voting to prevent false positives and automatically marks attendance once per day.
- **Desktop Analytics & Reports:** View daily summary cards, absent student lists, date-wise attendance reports, and one-click CSV exports.
- **Companion Web Portal:** A Flask + Bootstrap dashboard reading directly from `attendance.db` for browser viewing and CSV downloads.

## Tech Stack
- **Language:** Python 3.13
- **Computer Vision:** OpenCV (`opencv-contrib-python`), NumPy
- **Desktop GUI:** Tkinter
- **Web Dashboard:** Flask, HTML5, Bootstrap
- **Database:** SQLite3 (WAL mode)

## Project Structure
```text
test_face_recognition/
├── test_face_recognition.py   # Main Tkinter desktop application & OpenCV engine
├── web_app.py                 # Companion Flask web server
├── templates/
│   └── index.html             # Web dashboard UI
├── requirements.txt           # Python dependencies
├── .gitignore                 # Excludes local DB & biometric data
└── README.md